"""Settings of the LLM reader: the models, the llama.cpp packages and the prompts."""

import os

# any OpenAI compatible server (Ollama, LM Studio, vLLM...) in place of the one this tool runs: its url up to /v1
llm_url_env = 'E2A_SML_LLM_URL'
llm_api_key_env = 'E2A_SML_LLM_API_KEY'
# one of llm_devices, for the GUI
llm_device_env = 'E2A_SML_DEVICE'

# Q4_K_M files at a pinned commit. memory_gb: what the model needs with its context
llm_models = {
    "qwen3.5-4b": {"label": "Qwen3.5 4B", "repo": "unsloth/Qwen3.5-4B-GGUF", "revision": "e87f176479d0855a907a41277aca2f8ee7a09523", "file": "Qwen3.5-4B-Q4_K_M.gguf", "size_gb": 2.7, "memory_gb": 5},
    "qwen3.5-9b": {"label": "Qwen3.5 9B", "repo": "unsloth/Qwen3.5-9B-GGUF", "revision": "3885219b6810b007914f3a7950a8d1b469d598a5", "file": "Qwen3.5-9B-Q4_K_M.gguf", "size_gb": 5.7, "memory_gb": 8},
}
# auto: the biggest one that fits in the free memory of the GPU, the smallest one on a CPU
llm_model_auto = 'auto'
llm_devices = ['auto', 'cuda', 'vulkan', 'cpu']

# pinned: llama.cpp makes several releases a day
llamacpp_version = 'b13679'
llamacpp_release = f'https://github.com/ggml-org/llama.cpp/releases/download/{llamacpp_version}'
llamacpp_name = f'llama-{llamacpp_version}-bin'
# sm_min: the oldest NVIDIA GPU a CUDA build has kernels for. Best first for each machine
llamacpp_packages = {
    "linux-x64-cuda13": {"system": "linux", "machines": ["x86_64", "amd64"], "backend": "cuda", "sm_min": 75, "glibc_min": "2.39", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-cuda-13.5-x64.tar.gz", f"{llamacpp_release}/cudart-{llamacpp_name}-ubuntu-cuda-13.5-x64.tar.gz"]},
    "linux-x64-cuda12": {"system": "linux", "machines": ["x86_64", "amd64"], "backend": "cuda", "glibc_min": "2.39", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-cuda-12.8-x64.tar.gz", f"{llamacpp_release}/cudart-{llamacpp_name}-ubuntu-cuda-12.8-x64.tar.gz"]},
    "linux-x64-vulkan": {"system": "linux", "machines": ["x86_64", "amd64"], "backend": "vulkan", "glibc_min": "2.35", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-vulkan-x64.tar.gz"]},
    "linux-x64-cpu": {"system": "linux", "machines": ["x86_64", "amd64"], "backend": "cpu", "glibc_min": "2.35", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-x64.tar.gz"]},
    "linux-arm64-cuda13": {"system": "linux", "machines": ["aarch64", "arm64"], "backend": "cuda", "sm_min": 75, "glibc_min": "2.39", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-cuda-13.5-arm64.tar.gz", f"{llamacpp_release}/cudart-{llamacpp_name}-ubuntu-cuda-13.5-arm64.tar.gz"]},
    "linux-arm64-vulkan": {"system": "linux", "machines": ["aarch64", "arm64"], "backend": "vulkan", "glibc_min": "2.39", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-vulkan-arm64.tar.gz"]},
    "linux-arm64-cpu": {"system": "linux", "machines": ["aarch64", "arm64"], "backend": "cpu", "glibc_min": "2.39", "urls": [f"{llamacpp_release}/{llamacpp_name}-ubuntu-arm64.tar.gz"]},
    "windows-x64-cuda13": {"system": "win32", "machines": ["amd64", "x86_64"], "backend": "cuda", "sm_min": 75, "urls": [f"{llamacpp_release}/{llamacpp_name}-win-cuda-13.5-x64.zip", f"{llamacpp_release}/cudart-llama-bin-win-cuda-13.5-x64.zip"]},
    "windows-x64-cuda12": {"system": "win32", "machines": ["amd64", "x86_64"], "backend": "cuda", "urls": [f"{llamacpp_release}/{llamacpp_name}-win-cuda-12.4-x64.zip", f"{llamacpp_release}/cudart-llama-bin-win-cuda-12.4-x64.zip"]},
    "windows-x64-vulkan": {"system": "win32", "machines": ["amd64", "x86_64"], "backend": "vulkan", "urls": [f"{llamacpp_release}/{llamacpp_name}-win-vulkan-x64.zip"]},
    "windows-x64-cpu": {"system": "win32", "machines": ["amd64", "x86_64"], "backend": "cpu", "urls": [f"{llamacpp_release}/{llamacpp_name}-win-cpu-x64.zip"]},
    "windows-arm64-cpu": {"system": "win32", "machines": ["arm64", "aarch64"], "backend": "cpu", "urls": [f"{llamacpp_release}/{llamacpp_name}-win-cpu-arm64.zip"]},
    "macos-arm64": {"system": "darwin", "machines": ["arm64"], "backend": "metal", "macos_min": "13.3", "urls": [f"{llamacpp_release}/{llamacpp_name}-macos-arm64.tar.gz"]},
    "macos-arm64-cpu": {"system": "darwin", "machines": ["arm64"], "backend": "cpu", "macos_min": "13.3", "urls": [f"{llamacpp_release}/{llamacpp_name}-macos-arm64.tar.gz"]},
    # llama.cpp has no package for an Intel Mac: compiled there once, from its source in the archive of llama-cpp-python
    "macos-x64-source": {"system": "darwin", "machines": ["x86_64"], "backend": "cpu", "source": "llama_cpp_python-0.3.38/vendor/llama.cpp", "sha256": "0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f", "urls": ["https://files.pythonhosted.org/packages/6c/50/e3eba8a25c3927659da15d80bdc3f5ce8692f4f7cda16eeabde5185e1164/llama_cpp_python-0.3.38.tar.gz"]},
}
# the server alone. No Metal: its code does not suit the GPU of an Intel Mac
llamacpp_build_options = [
    '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF', '-DGGML_NATIVE=ON', '-DGGML_METAL=OFF', '-DGGML_OPENMP=OFF', '-DGGML_CCACHE=OFF', '-DLLAMA_OPENSSL=OFF',
    '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF'
]

llm_context = 8192
# 0 makes small models repeat themselves
llm_temperature = 0.2
# seconds without an answer before giving up: a CPU needs minutes for a long passage
llm_timeout = 1200

# how many paragraphs back the other person of a dialogue is looked for
turns_back = 6
# a request: at most this many speeches and utf-8 bytes of text (3 bytes per token or more, whatever the script). A small
# model mixes up the speakers of longer passages
passage_speeches = 20
passage_bytes = 5500
# the end of the passage before, with who said what
before_bytes = 900
# a narration or a speech longer than this is given without its middle
long_text_bytes = 2000
# names already found that are given with each passage, the ones who speak most
known_max = 40
# characters described in one request, with this many extracts of the text for each
people_batch = 8
people_extracts = 3
extract_bytes = 600
# who tells the book as "I" is asked on this many extracts, two must agree
teller_extracts = 5
teller_bytes = 700

narrator_name = 'Narrator'
ages = ['adult', 'child', 'teen', 'elder']
genders = ['male', 'female', 'unknown']

system_prompt = 'You prepare a novel for a full cast audiobook: you find who says each speech. The novel can be in any language. Answer in JSON only.'

# {known}, {before}, {text}
speakers_prompt = '''Characters known so far: {known}

Just before, <who said it> after each speech:
"""
{before}
"""

Text, each speech has its number in front of it:
"""
{text}
"""

For each number, the name of the character who says this speech.
- A name as the text writes it, always the same one for the same person. Never "he" or "she": find who it is.
- Two speeches in one paragraph are nearly always said by the same person. When a new paragraph starts with a speech and nobody is named, the two persons who talk usually answer each other.
- The one a speech is said to ("Come here, Tom") is not the one who says it.
- Somebody without a name: a short description in the words of the text, like "the coachman". Who tells the story as "I": the name when it is known, else "narrator".
- Words between quotation marks that nobody says (a title, a sign, a word the book quotes): "narrator".'''

# {lines}. For the speeches that nothing separates from what the book tells: lines that start with a dash, French « ».
# Asked with the names in one question, a small model answers both badly
told_prompt = '''Each line below is said aloud by somebody of a novel, and the book may tell inside the same line who says it and what this person does.

{lines}

For each number, the words of the line that the book tells, copied exactly: not the words said aloud. For "— Where is it? asked Tom, looking around. I lost it." the answer is ["asked Tom, looking around"]. When the whole line is said aloud, the answer is [].'''

# {extracts}
people_prompt = '''Extracts of a novel, for each of its characters:

{extracts}

For each number:
- "gender": as told, or as understood from the name, the title and the grammar of the extracts, else "unknown".
- "age": "adult", unless the extracts tell that this character is a "child" (a little boy or girl), a "teen" (12 to 17 years) or an "elder" (an old man or woman, over 65 years).'''

# {names}
same_prompt = '''These are the speakers of a novel, found passage after passage, so the same person may be there twice under two names:

{names}

Group the numbers that are certainly the same person: a first name and the full name, a nickname, a title and the name. Two members of one family are two persons. When in doubt, leave them apart. Only the groups of two or more, an empty list when there is none.'''

# {names}, {text}
teller_prompt = '''What a novel tells between its speeches, with <who says it> after each speech:
"""
{text}
"""

"teller": how the one who tells this novel speaks of himself or herself: "I" when he or she takes part in the story (I said, he asked me, we went), "nobody" when the text only has he, she, they and names.
"name": when the teller is "I", which of these speakers it is: {names}. The speech beside "I said" is said by the teller. Else "".'''

# {text}
language_prompt = '''Text:
"""
{text}
"""

"language": the language this text is written in, in English. "code": its ISO 639-3 code, three letters.'''

def external_server()->dict|None:
    """The server of the user, None to run one here."""
    url = os.environ.get(llm_url_env, '').strip().rstrip('/')
    if not url:
        return None
    return {"url": url, "api_key": os.environ.get(llm_api_key_env, '').strip()}
