"""Qwen on this machine with llama.cpp's llama-server, or on the OpenAI compatible server of the user."""

import atexit
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .llm_config import (
    external_server, llamacpp_build_options, llamacpp_packages, llm_context, llm_model_auto, llm_models, llm_temperature, llm_timeout
)

Progress = Callable[[str, int], None]
# the ones that must not outlive this tool
running = set()

@atexit.register
def stop_all()->None:
    for llm in list(running):
        llm.stop()

class NoRedirect(urllib.request.HTTPRedirectHandler):
    # the API key must not follow a redirection to another host
    def redirect_request(self, *args:object)->None:
        return None

def nvidia_gpu()->dict|None:
    """Compute capability (75 for 7.5) and free memory of the best NVIDIA GPU, None without one."""
    try:
        run = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap,memory.free', '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    gpus = []
    for line in run.stdout.splitlines() if run.returncode == 0 else []:
        try:
            cap, free = line.split(',')
            gpus.append({"sm": round(float(cap) * 10), "free_gb": float(free) / 1024})
        except ValueError:
            continue
    return max(gpus, key=lambda gpu: gpu['free_gb'], default=None)

def find_packages(device:str='auto', gpu:dict|None=None)->list[str]:
    """The llama.cpp packages to try on this machine, best first."""
    machine = platform.machine().lower()
    if device == 'auto':
        backends = ['metal', 'cpu'] if sys.platform == 'darwin' else ['cuda', 'vulkan', 'cpu'] if gpu else ['cpu']
    else:
        backends = [device] if device == 'cpu' else [device, 'cpu']
    def version(text:str)->tuple:
        return tuple(int(x) for x in re.findall(r'\d+', text)[:2])
    libc, libc_version = platform.libc_ver()
    found = []
    for name, package in llamacpp_packages.items():
        if package['system'] != sys.platform or machine not in package['machines'] or package['backend'] not in backends:
            continue
        if 'glibc_min' in package and (libc != 'glibc' or version(libc_version) < version(package['glibc_min'])):
            continue
        if 'macos_min' in package and version(platform.mac_ver()[0]) < version(package['macos_min']):
            continue
        if gpu and package['backend'] == 'cuda' and gpu['sm'] < package.get('sm_min', 0):
            continue
        found.append(name)
    return sorted(found, key=lambda name: backends.index(llamacpp_packages[name]['backend']))

def install_package(name:str, data_root:str|Path, progress:Progress)->Path:
    """Download llama-server once into the data directory, compile it on an Intel Mac, and return its path."""
    package = llamacpp_packages[name]
    folder = Path(data_root, 'llamacpp', name).resolve()
    server = folder / ('llama-server.exe' if sys.platform == 'win32' else 'llama-server')
    marker = folder / 'installed.json'
    try:
        if json.loads(marker.read_text(encoding='utf-8')) == package['urls'] and server.is_file():
            return server
    except (OSError, ValueError):
        pass
    progress(f'Installing llama.cpp ({name})...', 6)
    if package.get('source'):
        _check_compiler()
    shutil.rmtree(folder, ignore_errors=True)
    work = folder / 'work'
    try:
        for url in package['urls']:
            unpacked = work / 'unpacked'
            unpacked.mkdir(parents=True)
            archive = work / url.rsplit('/', 1)[-1]
            # urllib sets no quarantine flag on macOS: the server starts without a prompt
            with urllib.request.urlopen(url, timeout=60) as response, open(archive, 'wb') as f:
                shutil.copyfileobj(response, f, 1 << 20)
            if package.get('source'):
                _build(package, archive, unpacked, server, progress)
            elif archive.suffix == '.zip':
                with zipfile.ZipFile(archive) as bundle:
                    bundle.extractall(unpacked)
            else:
                _untar(archive, unpacked)
            if not package.get('source'):
                # flat in one folder: the server looks for its libraries beside itself
                names = list(unpacked.iterdir())
                for path in (names[0] if len(names) == 1 and names[0].is_dir() else unpacked).iterdir():
                    os.replace(path, folder / path.name)
            shutil.rmtree(work)
        if not server.is_file():
            error = f'{server.name} is not in the package {name}'
            raise RuntimeError(error)
        if sys.platform != 'win32':
            server.chmod(server.stat().st_mode | 0o755)
        marker.write_text(json.dumps(package['urls']), encoding='utf-8')
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return server

def _untar(archive:Path, folder:Path, prefix:str='')->None:
    with tarfile.open(archive, 'r:gz') as bundle:
        members = [member for member in bundle if member.name.startswith(prefix)]
        # the filter refuses paths and links out of the folder, the pythons before 3.10.12 have none
        bundle.extractall(folder, members=members, **({'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}))

def _check_compiler()->None:
    if shutil.which('cmake') is None:
        error = 'llama.cpp has no package for this Mac and must be compiled: install cmake first (brew install cmake).'
        raise RuntimeError(error)
    if sys.platform == 'darwin' and subprocess.run(['xcode-select', '-p'], stdin=subprocess.DEVNULL, capture_output=True).returncode != 0:
        error = "llama.cpp has no package for this Mac and must be compiled: install Apple's compiler first (xcode-select --install)."
        raise RuntimeError(error)

def _build(package:dict, archive:Path, folder:Path, server:Path, progress:Progress)->None:
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != package['sha256']:
        error = f'{archive.name} is not the expected file (sha256 {digest})'
        raise RuntimeError(error)
    progress('Compiling llama.cpp for this machine, once. It takes several minutes...', 7)
    _untar(archive, folder, f"{package['source']}/")
    build = folder / 'build'
    # the compiler of the system: one of Homebrew comes without the headers of macOS
    compiler = ['-DCMAKE_C_COMPILER=/usr/bin/cc', '-DCMAKE_CXX_COMPILER=/usr/bin/c++'] if sys.platform == 'darwin' else []
    env = {k: v for k, v in os.environ.items() if k not in ('CC', 'CXX', 'CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'CPATH', 'LIBRARY_PATH')}
    jobs = max(1, min(os.cpu_count() or 1, int(_memory_gb() / 2)))
    for cmd in (
        ['cmake', '-S', str(folder / package['source']), '-B', str(build), *llamacpp_build_options, *compiler],
        ['cmake', '--build', str(build), '--config', 'Release', '--target', 'llama-server', '--parallel', str(jobs)],
    ):
        run = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        if run.returncode != 0:
            lines = [line.strip() for line in run.stdout.splitlines() if line.strip()]
            first = next((i for i, line in enumerate(lines) if re.search(r'\berror\b', line, re.IGNORECASE)), -6)
            error = f"llama.cpp did not compile: {' | '.join(lines[first:][:6])}"
            raise RuntimeError(error)
    os.replace(build / 'bin' / server.name, server)

def _memory_gb()->float:
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3
    except (AttributeError, OSError, ValueError):
        return 8.0

class LLMServer:
    """One LLM that answers in JSON. Used as a context manager: the memory is free again at its end."""

    def __init__(self, data_root:str|Path, model:str=llm_model_auto, device:str='auto', progress:Progress|None=None)->None:
        self.data_root = Path(data_root)
        self.model = model
        self.device = device
        self.progress = progress if progress is not None else lambda message, percent: None
        self.external = external_server()
        self.process = None
        self.url = ''
        self.api_key = ''
        # the model as the messages and the cache name it
        self.label = ''
        self.log = []
        # what the external server refuses, not sent again
        self.refused = set()
        self.is_ollama = False
        self.opener = urllib.request.build_opener(NoRedirect)

    def __enter__(self)->'LLMServer':
        if self.external is not None:
            self._connect()
        else:
            self._start()
        return self

    def __exit__(self, *exc:object)->None:
        self.stop()

    def stop(self)->None:
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.process = None
        running.discard(self)

    def _connect(self)->None:
        self.url, self.api_key = self.external['url'], self.external['api_key']
        host = urllib.parse.urlsplit(self.url).hostname
        if self.model != llm_model_auto:
            self.label = self.model
        else:
            status, text = self._http('/models')
            try:
                self.label = json.loads(text)['data'][0]['id']
            except (ValueError, KeyError, IndexError, TypeError):
                error = f'The LLM server {host} gives no model ({status or text}). Name one with --llm-model.'
                raise RuntimeError(error) from None
        self.is_ollama = self._http('/api/version', base=self.url.removesuffix('/v1'))[0] == 200
        self.progress(f'Using {self.label} on {host}.', 8)

    def _start(self)->None:
        gpu = nvidia_gpu() if self.device in ('auto', 'cuda') else None
        attempts = find_packages(self.device, gpu)
        if not attempts:
            error = f'llama.cpp has no package for this machine ({sys.platform} {platform.machine()}). Set E2A_SML_LLM_URL to use another LLM server.'
            raise RuntimeError(error)
        for i, name in enumerate(attempts):
            backend = llamacpp_packages[name]['backend']
            try:
                server = install_package(name, self.data_root, self.progress)
                self._run(server, self._model_path(backend, gpu), backend)
                self.progress(f"{self.label} is ready on the {'CPU: a long book takes more than an hour' if backend == 'cpu' else 'GPU'}.", 9)
                return
            except Exception as e:
                self.stop()
                if i + 1 == len(attempts):
                    raise
                self.progress(f'{name} does not work here ({e}), trying {attempts[i + 1]}.', 6)

    def _model_path(self, backend:str, gpu:dict|None)->str:
        if self.model.lower().endswith('.gguf'):
            path = Path(self.model).expanduser().resolve()
            if not path.is_file():
                error = f'Model file not found: {path}'
                raise RuntimeError(error)
            self.label = path.name
            return str(path)
        name = self.model
        if name == llm_model_auto:
            # half of the memory of a Mac: the GPU shares it with everything else
            free_gb = {"cuda": gpu['free_gb'] if gpu else 0, "metal": _memory_gb() / 2}.get(backend, 0)
            fitting = [m for m in llm_models if llm_models[m]['memory_gb'] <= free_gb]
            name = fitting[-1] if fitting else next(iter(llm_models))
        if name not in llm_models:
            error = f"Unknown model {name}: use {', '.join([llm_model_auto, *llm_models])} or a .gguf file."
            raise RuntimeError(error)
        cfg = llm_models[name]
        self.label = cfg['label']
        folder = self.data_root / 'models' / 'llm'
        if not (folder / cfg['file']).is_file():
            self.progress(f"Downloading {cfg['label']} ({cfg['size_gb']} GB), once...", 7)
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo_id=cfg['repo'], filename=cfg['file'], revision=cfg['revision'], local_dir=str(folder))

    def _run(self, server:Path, model_path:str, backend:str)->None:
        if backend != 'cpu':
            # without a GPU it can use, llama-server runs on the CPU and does not tell
            run = subprocess.run([str(server), '--list-devices'], cwd=server.parent, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors='replace', timeout=120)
            prefix = {"cuda": "cuda", "vulkan": "vulkan", "metal": "mtl"}[backend]
            if not any(line.strip().lower().startswith((prefix, backend)) for line in (run.stdout + run.stderr).splitlines()):
                error = f'no {backend} device'
                raise RuntimeError(error)
        self.progress(f'Loading {self.label}...', 8)
        self.api_key = secrets.token_urlsafe(24)
        # never through a proxy: HTTP_PROXY would catch 127.0.0.1
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_ARG_') and k != 'OMP_NUM_THREADS'}
        # not on the command line, that every user of the machine can read
        env['LLAMA_API_KEY'] = self.api_key
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        self.url = f'http://127.0.0.1:{port}/v1'
        # --parallel 1: the whole context for one request. --reasoning off: no thinking aloud before the JSON
        cmd = [str(server), '--model', model_path, '--host', '127.0.0.1', '--port', str(port), '--ctx-size', str(llm_context), '--parallel', '1', '--cache-ram', '0', '--reasoning', 'off', '--no-ui', '--no-slots', '--offline', '--log-verbosity', '2']
        if backend == 'cpu':
            cmd += ['--device', 'none']
        # a group of its own: Ctrl+C is for this tool, which stops the server
        options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == 'win32' else {"start_new_session": True}
        self.log = []
        self.process = subprocess.Popen(cmd, cwd=server.parent, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options)
        running.add(self)
        threading.Thread(target=self._drain, args=(self.process,), daemon=True).start()
        while self._http('/health', base=self.url.removesuffix('/v1'))[0] != 200:
            if self.process is None or self.process.poll() is not None:
                error = self._death()
                raise RuntimeError(error)
            time.sleep(0.25)

    def _drain(self, process:subprocess.Popen)->None:
        # read to the end: a full pipe blocks the server
        for line in iter(process.stdout.readline, b''):
            self.log = (self.log + [line.decode('utf-8', errors='replace').strip()])[-6:]

    def _death(self)->str:
        if self.process is None:
            return 'llama-server was stopped'
        time.sleep(0.5)
        code = self.process.poll()
        reason = ' (out of memory)' if code == -getattr(signal, 'SIGKILL', 9) else ''
        return f"llama-server stopped with code {code}{reason}: {' | '.join(line for line in self.log if line)}"

    def _http(self, path:str, body:dict|None=None, base:str|None=None)->tuple[int,str]:
        """One exchange as (status, text), status 0 when there is no answer."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        request = urllib.request.Request((base or self.url) + path, data=json.dumps(body).encode('utf-8') if body is not None else None, headers=headers)
        try:
            with self.opener.open(request, timeout=llm_timeout if body is not None else 10) as response:
                return response.status, response.read().decode('utf-8', errors='replace')
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode('utf-8', errors='replace')
        except (OSError, ValueError) as e:
            return 0, f'{type(e).__name__}: {e}'

    def ask(self, system:str, prompt:str, schema:dict, max_tokens:int=1024)->dict|None:
        """The answer to one question as a dict that follows schema, None when there is no usable one."""
        for attempt in range(3):
            text = self._chat(system, prompt, schema, max_tokens, llm_temperature * (attempt + 1))
            # an external server may put its thinking or a code fence around the JSON
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
            try:
                answer = json.loads(text[text.index('{'):text.rindex('}') + 1])
            except ValueError:
                continue
            if isinstance(answer, dict):
                return answer
        return None

    def _chat(self, system:str, prompt:str, schema:dict, max_tokens:int, temperature:float)->str:
        if self.external is not None:
            # some servers ignore response_format
            prompt = f'{prompt}\n\nAnswer with one JSON object of this JSON schema:\n{json.dumps(schema)}'
        tries = 0
        while True:
            body = {
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}},
            }
            if self.external is not None:
                body['model'] = self.label
                if self.is_ollama:
                    # a thinking model spends max_tokens before its answer
                    body['reasoning_effort'] = 'none'
                for field in self.refused:
                    value = body.pop(field, None)
                    if field == 'max_tokens':
                        body['max_completion_tokens'] = value
            status, text = self._http('/chat/completions', body)
            if status == 200:
                try:
                    return json.loads(text)['choices'][0]['message']['content'] or ''
                except (ValueError, KeyError, IndexError, TypeError):
                    return ''
            if self.external is None:
                error = f'llama-server: {status} {text[:300]}' if self.process is not None and self.process.poll() is None else self._death()
                raise RuntimeError(error)
            field = next((f for f in ('max_tokens', 'temperature', 'reasoning_effort', 'response_format') if f in body and f in text), 'response_format' if 'response_format' in body else None)
            if status in (400, 422) and field is not None:
                self.refused.add(field)
                continue
            tries += 1
            if tries > 4 or (status and status not in (408, 409, 429) and status < 500):
                error = f'LLM server {urllib.parse.urlsplit(self.url).hostname}: {status} {text[:300]}'
                raise RuntimeError(error)
            time.sleep(2 ** tries)
