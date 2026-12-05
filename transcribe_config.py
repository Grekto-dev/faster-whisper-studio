"""Shared hardware inspection, flag schema, and faster-whisper argument builders."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, List, Optional

import ctranslate2
import faster_whisper
from faster_whisper.tokenizer import _LANGUAGE_CODES

from formatters import SUPPORTED_FORMATS

LANGUAGE_NAMES: Dict[str, str] = {
    "pt": "Português (pt)",
    "en": "Inglês (en)",
    "es": "Espanhol (es)",
    "fr": "Francês (fr)",
    "de": "Alemão (de)",
    "it": "Italiano (it)",
    "ja": "Japonês (ja)",
    "zh": "Chinês (zh)",
    "ko": "Coreano (ko)",
    "ru": "Russo (ru)",
    "ar": "Árabe (ar)",
    "hi": "Hindi (hi)",
    "nl": "Holandês (nl)",
    "pl": "Polonês (pl)",
    "tr": "Turco (tr)",
    "uk": "Ucraniano (uk)",
}

FLAG_CATEGORIES: List[tuple[str, str]] = [
    ("pipeline", "Essenciais && Pipeline"),
    ("decoding", "Decodificação"),
    ("prompt", "Prompt && Vocabulário"),
    ("timestamps", "Timestamps && Cortes"),
    ("thresholds", "Filtros && Idioma"),
    ("vad", "Silero VAD"),
]

# Complete schema for WhisperModel.transcribe, BatchedInferencePipeline.transcribe, and VadOptions.
FLAG_SCHEMA: List[Dict[str, Any]] = [
    # Pipeline
    {"key": "language", "cat": "pipeline", "type": "language", "label": "Idioma do áudio", "default": "auto", "desc": "Código ISO do idioma falado (ex: pt, en) ou 'auto' para detecção automática nos primeiros 30s."},
    {"key": "task", "cat": "pipeline", "type": "select", "options": ["transcribe", "translate"], "label": "Tarefa", "default": "transcribe", "desc": "'transcribe' mantém o idioma original; 'translate' traduz a fala para o inglês."},
    {"key": "batched_mode", "cat": "pipeline", "type": "bool", "label": "Modo Batched (BatchedInferencePipeline)", "default": False, "desc": "Processa chunks de áudio em lote para máxima velocidade na GPU (usa VAD automaticamente)."},
    {"key": "batch_size", "cat": "pipeline", "type": "int", "min": 1, "max": 256, "step": 1, "label": "Tamanho do Lote", "default": 8, "desc": "Número máximo de requisições paralelas de decodificação no modo Batched."},
    {"key": "multilingual", "cat": "pipeline", "type": "bool", "label": "Multilíngue por segmento", "default": False, "desc": "Executa detecção de idioma separadamente em cada segmento (útil em áudios com troca de idioma)."},
    {"key": "log_progress", "cat": "pipeline", "type": "bool", "label": "Barra de progresso no console", "default": False, "desc": "Exibe barra de progresso tqdm no terminal durante a transcrição."},

    # Decoding
    {"key": "beam_size", "cat": "decoding", "type": "int", "min": 1, "max": 50, "step": 1, "label": "Beam Size", "default": 5, "desc": "Largura do beam search. Valores maiores aumentam precisão ao custo de velocidade."},
    {"key": "best_of", "cat": "decoding", "type": "int", "min": 1, "max": 50, "step": 1, "label": "Best Of", "default": 5, "desc": "Número de candidatos gerados quando a amostragem usa temperatura > 0."},
    {"key": "patience", "cat": "decoding", "type": "float", "min": 0.1, "max": 10.0, "step": 0.1, "label": "Patience", "default": 1.0, "desc": "Fator de paciência do beam search antes de encerrar hipóteses."},
    {"key": "length_penalty", "cat": "decoding", "type": "float", "min": -5.0, "max": 10.0, "step": 0.1, "label": "Penalidade de comprimento", "default": 1.0, "desc": "Constante exponencial aplicada ao tamanho da sequência no score do beam search."},
    {"key": "repetition_penalty", "cat": "decoding", "type": "float", "min": 0.1, "max": 10.0, "step": 0.05, "label": "Penalidade de repetição", "default": 1.0, "desc": "Penaliza tokens já gerados (valores > 1 reduzem repetições em loop)."},
    {"key": "no_repeat_ngram_size", "cat": "decoding", "type": "int", "min": 0, "max": 20, "step": 1, "label": "Bloqueio de N-gram repetido", "default": 0, "desc": "Impede repetição exata de sequências de N tokens (0 desativa)."},
    {"key": "temperature", "cat": "decoding", "type": "text", "label": "Temperatura(s)", "default": "0.0, 0.2, 0.4, 0.6, 0.8, 1.0", "desc": "Temperatura única ou lista separada por vírgula para fallback automático em falhas."},
    {"key": "max_new_tokens", "cat": "decoding", "type": "nullable_int", "label": "Máximo de novos tokens", "default": "", "desc": "Limite de tokens gerados por janela. Deixe vazio para usar o limite padrão do modelo (448)."},

    # Prompt & Context
    {"key": "initial_prompt", "cat": "prompt", "type": "textarea", "label": "Prompt inicial", "default": "", "desc": "Texto ou contexto prévio (nomes próprios, jargões, estilo de pontuação) para guiar o modelo."},
    {"key": "prefix", "cat": "prompt", "type": "text", "label": "Prefixo", "default": "", "desc": "Texto opcional inserido como prefixo forçado no início da primeira janela."},
    {"key": "hotwords", "cat": "prompt", "type": "text", "label": "Hotwords (palavras-chave)", "default": "", "desc": "Termos ou frases de dica para aumentar a chance de reconhecimento (sem efeito se 'prefix' estiver definido)."},
    {"key": "condition_on_previous_text", "cat": "prompt", "type": "bool", "label": "Condicionar no texto anterior", "default": True, "desc": "Usa a saída da janela anterior como contexto da próxima. Desativar evita loops de repetição."},
    {"key": "prompt_reset_on_temperature", "cat": "prompt", "type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "label": "Resetar prompt na temperatura", "default": 0.5, "desc": "Reinicia o prompt de contexto se a temperatura de fallback ultrapassar este valor."},
    {"key": "suppress_blank", "cat": "prompt", "type": "bool", "label": "Suprimir saídas em branco", "default": True, "desc": "Suprime tokens vazios no início da amostragem."},
    {"key": "suppress_tokens", "cat": "prompt", "type": "text", "label": "Tokens suprimidos", "default": "-1", "desc": "IDs de tokens separados por vírgula. -1 suprime símbolos não-verbais padrão; vazio desativa."},

    # Timestamps & Slicing
    {"key": "without_timestamps", "cat": "timestamps", "type": "bool", "label": "Sem timestamps internos", "default": False, "desc": "Amostra apenas tokens de texto sem gerar marcadores temporais."},
    {"key": "max_initial_timestamp", "cat": "timestamps", "type": "float", "min": 0.0, "max": 30.0, "step": 0.1, "label": "Timestamp inicial máximo (s)", "default": 1.0, "desc": "O primeiro timestamp não pode ser posterior a este tempo em segundos."},
    {"key": "word_timestamps", "cat": "timestamps", "type": "bool", "label": "Timestamps por palavra", "default": False, "desc": "Extrai início, fim e probabilidade de cada palavra individualmente via cross-attention + DTW."},
    {"key": "prepend_punctuations", "cat": "timestamps", "type": "text", "label": "Pontuações anexadas à frente", "default": "\"'“¿([{-", "desc": "Com word_timestamps ativo, mescla estas pontuações com a palavra seguinte."},
    {"key": "append_punctuations", "cat": "timestamps", "type": "text", "label": "Pontuações anexadas atrás", "default": "\"'.。,，!！?？:：”)]}、", "desc": "Com word_timestamps ativo, mescla estas pontuações com a palavra anterior."},
    {"key": "hallucination_silence_threshold", "cat": "timestamps", "type": "nullable_float", "label": "Limite de silêncio p/ alucinação (s)", "default": "", "desc": "Com word_timestamps ativo, pula períodos silenciosos maiores que este limite ao detectar possível alucinação."},
    {"key": "chunk_length", "cat": "timestamps", "type": "nullable_int", "label": "Duração do chunk (s)", "default": "", "desc": "Sobrescreve o chunk_length padrão (30s) do FeatureExtractor."},
    {"key": "clip_timestamps", "cat": "timestamps", "type": "text", "label": "Clip Timestamps", "default": "0", "desc": "Lista start,end,start,end em segundos para transcrever trechos específicos (ignora VAD quando diferente de 0)."},

    # Thresholds & Language Detection
    {"key": "compression_ratio_threshold", "cat": "thresholds", "type": "nullable_float", "label": "Limite de razão de compressão", "default": "2.4", "desc": "Se a compressão gzip do texto exceder este valor, considera falha/repetição (vazio desativa)."},
    {"key": "log_prob_threshold", "cat": "thresholds", "type": "nullable_float", "label": "Limite de log-probabilidade", "default": "-1.0", "desc": "Se a log-probabilidade média ficar abaixo deste valor, tenta fallback (vazio desativa)."},
    {"key": "no_speech_threshold", "cat": "thresholds", "type": "nullable_float", "label": "Limite de ausência de fala", "default": "0.6", "desc": "Probabilidade acima da qual o segmento é tratado como silêncio (em conjunto com log_prob)."},
    {"key": "language_detection_threshold", "cat": "thresholds", "type": "nullable_float", "label": "Confiança mínima de idioma", "default": "0.5", "desc": "Probabilidade mínima para aceitar o idioma detectado nos primeiros segmentos."},
    {"key": "language_detection_segments", "cat": "thresholds", "type": "int", "min": 1, "max": 50, "step": 1, "label": "Segmentos para detectar idioma", "default": 1, "desc": "Quantidade de janelas de áudio analisadas na detecção automática de idioma."},

    # Silero VAD
    {"key": "vad_filter", "cat": "vad", "type": "bool", "label": "Ativar Filtro Silero VAD", "default": False, "desc": "Remove trechos sem fala antes da transcrição, reduzindo alucinações em silêncios longos."},
    {"key": "vad.threshold", "cat": "vad", "type": "float", "min": 0.0, "max": 1.0, "step": 0.05, "label": "VAD Threshold (fala)", "default": 0.5, "desc": "Probabilidade acima da qual o chunk é classificado como fala."},
    {"key": "vad.neg_threshold", "cat": "vad", "type": "nullable_float", "label": "VAD Neg Threshold (silêncio)", "default": "", "desc": "Limite inferior para encerrar um segmento de fala (vazio usa threshold - 0.15)."},
    {"key": "vad.min_speech_duration_ms", "cat": "vad", "type": "int", "min": 0, "max": 60000, "step": 50, "label": "Duração mínima de fala (ms)", "default": 0, "desc": "Descarta blocos de fala mais curtos que este valor em milissegundos."},
    {"key": "vad.max_speech_duration_s", "cat": "vad", "type": "text", "label": "Duração máxima de fala (s)", "default": "inf", "desc": "Divide blocos de fala maiores que este limite (use 'inf' para ilimitado; no modo Batched usa chunk_length)."},
    {"key": "vad.min_silence_duration_ms", "cat": "vad", "type": "int", "min": 0, "max": 60000, "step": 50, "label": "Silêncio mínimo para corte (ms)", "default": 2000, "desc": "Tempo de silêncio aguardado antes de separar dois blocos de fala."},
    {"key": "vad.speech_pad_ms", "cat": "vad", "type": "int", "min": 0, "max": 10000, "step": 50, "label": "Margem (padding) de fala (ms)", "default": 400, "desc": "Milissegundos adicionados antes e depois de cada bloco de fala detectado."},
]

DEFAULT_FLAGS: Dict[str, Any] = {f["key"]: f["default"] for f in FLAG_SCHEMA}

DEFAULT_MODEL_CONFIG: Dict[str, Any] = {
    "model_size_or_path": "large-v3-turbo",
    "device": "auto",
    "device_index": "0",
    "compute_type": "default",
    "cpu_threads": 0,
    "num_workers": 1,
    "download_root": "",
    "local_files_only": False,
    "revision": "",
    "use_auth_token": "",
}


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    if isinstance(val, str) and val.strip().lower() in ("none", "null", ""):
        return None
    if isinstance(val, str) and val.strip().lower() in ("inf", "infinity"):
        return float("inf")
    return float(val)


def _opt_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    if isinstance(val, str) and val.strip().lower() in ("none", "null", ""):
        return None
    return int(val)


def _opt_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val)
    return s if s != "" else None


def _parse_temperature(val: Any) -> Any:
    if val is None or val == "":
        return [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list):
        return [float(x) for x in val]
    parts = [p.strip() for p in str(val).split(",") if p.strip()]
    if not parts:
        return [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    floats = [float(p) for p in parts]
    return floats[0] if len(floats) == 1 else floats


def _parse_suppress_tokens(val: Any) -> Optional[List[int]]:
    if val is None or val == "":
        return None
    if isinstance(val, list):
        return [int(x) for x in val]
    s = str(val).strip()
    if s.lower() in ("none", "null", ""):
        return None
    return [int(p.strip()) for p in s.split(",") if p.strip()]


def _parse_clip_timestamps(val: Any, batched: bool) -> Any:
    if val is None:
        return None if batched else "0"
    if isinstance(val, list):
        if batched:
            if val and isinstance(val[0], dict):
                return val
            floats = [float(x) for x in val]
            return [
                {"start": floats[i], "end": floats[i + 1]}
                for i in range(0, len(floats) - 1, 2)
            ]
        return [float(x) for x in val]

    s = str(val).strip()
    if not s or s == "0":
        return None if batched else "0"

    if batched:
        nums = [float(p.strip()) for p in s.split(",") if p.strip()]
        if len(nums) < 2 or len(nums) % 2 != 0:
            raise ValueError(
                "No modo Batched, clip_timestamps deve ter pares start,end (ex: 0,15,20,35)."
            )
        return [{"start": nums[i], "end": nums[i + 1]} for i in range(0, len(nums), 2)]
    return s


def build_transcribe_kwargs(raw: Dict[str, Any], batched: bool) -> Dict[str, Any]:
    """Normalize flat UI flags (or nested vad_parameters) into faster-whisper transcribe kwargs."""
    lang = _opt_str(raw.get("language"))
    if lang and lang.lower() in ("auto", "detect"):
        lang = None

    vad_raw = raw.get("vad_parameters")
    if not isinstance(vad_raw, dict):
        vad_raw = {
            "threshold": raw.get("vad.threshold", 0.5),
            "neg_threshold": raw.get("vad.neg_threshold", ""),
            "min_speech_duration_ms": raw.get("vad.min_speech_duration_ms", 0),
            "max_speech_duration_s": raw.get("vad.max_speech_duration_s", "inf"),
            "min_silence_duration_ms": raw.get("vad.min_silence_duration_ms", 2000),
            "speech_pad_ms": raw.get("vad.speech_pad_ms", 400),
        }

    vad_params: Dict[str, Any] = {}
    if vad_raw.get("threshold") not in (None, ""):
        vad_params["threshold"] = float(vad_raw["threshold"])
    neg = _opt_float(vad_raw.get("neg_threshold"))
    if neg is not None:
        vad_params["neg_threshold"] = neg
    if vad_raw.get("min_speech_duration_ms") not in (None, ""):
        vad_params["min_speech_duration_ms"] = int(vad_raw["min_speech_duration_ms"])
    max_speech = _opt_float(vad_raw.get("max_speech_duration_s"))
    if max_speech is not None and not batched:
        vad_params["max_speech_duration_s"] = max_speech
    if vad_raw.get("min_silence_duration_ms") not in (None, ""):
        vad_params["min_silence_duration_ms"] = int(vad_raw["min_silence_duration_ms"])
    if vad_raw.get("speech_pad_ms") not in (None, ""):
        vad_params["speech_pad_ms"] = int(vad_raw["speech_pad_ms"])

    kwargs: Dict[str, Any] = {
        "language": lang,
        "task": str(raw.get("task") or "transcribe"),
        "log_progress": bool(raw.get("log_progress", False)),
        "beam_size": int(raw.get("beam_size", 5)),
        "best_of": int(raw.get("best_of", 5)),
        "patience": float(raw.get("patience", 1.0)),
        "length_penalty": float(raw.get("length_penalty", 1.0)),
        "repetition_penalty": float(raw.get("repetition_penalty", 1.0)),
        "no_repeat_ngram_size": int(raw.get("no_repeat_ngram_size", 0)),
        "temperature": _parse_temperature(raw.get("temperature")),
        "compression_ratio_threshold": _opt_float(raw.get("compression_ratio_threshold", 2.4)),
        "log_prob_threshold": _opt_float(raw.get("log_prob_threshold", -1.0)),
        "no_speech_threshold": _opt_float(raw.get("no_speech_threshold", 0.6)),
        "condition_on_previous_text": bool(raw.get("condition_on_previous_text", True)),
        "prompt_reset_on_temperature": float(raw.get("prompt_reset_on_temperature", 0.5)),
        "initial_prompt": _opt_str(raw.get("initial_prompt")),
        "prefix": _opt_str(raw.get("prefix")),
        "suppress_blank": bool(raw.get("suppress_blank", True)),
        "suppress_tokens": _parse_suppress_tokens(raw.get("suppress_tokens", [-1])),
        "without_timestamps": bool(raw.get("without_timestamps", batched)),
        "max_initial_timestamp": float(raw.get("max_initial_timestamp", 1.0)),
        "word_timestamps": bool(raw.get("word_timestamps", False)),
        "prepend_punctuations": str(raw.get("prepend_punctuations", "\"'“¿([{-")),
        "append_punctuations": str(raw.get("append_punctuations", "\"'.。,，!！?？:：”)]}、")),
        "multilingual": bool(raw.get("multilingual", False)),
        "vad_filter": bool(raw.get("vad_filter", batched)),
        "vad_parameters": vad_params or None,
        "max_new_tokens": _opt_int(raw.get("max_new_tokens")),
        "chunk_length": _opt_int(raw.get("chunk_length")),
        "clip_timestamps": _parse_clip_timestamps(raw.get("clip_timestamps"), batched=batched),
        "hallucination_silence_threshold": _opt_float(raw.get("hallucination_silence_threshold")),
        "hotwords": _opt_str(raw.get("hotwords")),
        "language_detection_threshold": _opt_float(raw.get("language_detection_threshold", 0.5)),
        "language_detection_segments": int(raw.get("language_detection_segments", 1)),
    }

    if batched:
        kwargs["batch_size"] = max(1, int(raw.get("batch_size", 8)))

    return kwargs


def serialize_segment(seg: Any) -> Dict[str, Any]:
    """Convert a faster-whisper Segment dataclass into a plain dictionary."""
    words = None
    if getattr(seg, "words", None) is not None:
        words = [
            {
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "word": w.word,
                "probability": round(float(w.probability), 4),
            }
            for w in seg.words
        ]
    return {
        "id": int(seg.id),
        "seek": int(seg.seek),
        "start": round(float(seg.start), 3),
        "end": round(float(seg.end), 3),
        "text": seg.text,
        "tokens": list(seg.tokens),
        "avg_logprob": round(float(seg.avg_logprob), 5),
        "compression_ratio": round(float(seg.compression_ratio), 4),
        "no_speech_prob": round(float(seg.no_speech_prob), 5),
        "temperature": float(seg.temperature) if seg.temperature is not None else None,
        "words": words,
    }


def _to_plain_dict(obj: Any) -> Optional[Dict[str, Any]]:
    """Convert a dataclass instance or mapping into a plain dict safely."""
    if obj is None:
        return None
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return None


def serialize_info(info: Any) -> Dict[str, Any]:
    """Convert a faster-whisper TranscriptionInfo dataclass into a plain dictionary."""
    opts = _to_plain_dict(getattr(info, "transcription_options", None))
    if opts and opts.get("initial_prompt") is not None and not isinstance(opts["initial_prompt"], str):
        opts["initial_prompt"] = list(opts["initial_prompt"])
    vad = _to_plain_dict(getattr(info, "vad_options", None))
    if vad and vad.get("max_speech_duration_s") == float("inf"):
        vad["max_speech_duration_s"] = "inf"
    probs = None
    if getattr(info, "all_language_probs", None):
        probs = [[lang, round(float(p), 5)] for lang, p in info.all_language_probs[:15]]
    return {
        "language": info.language,
        "language_probability": round(float(info.language_probability), 4),
        "duration": round(float(info.duration), 3),
        "duration_after_vad": round(float(info.duration_after_vad), 3),
        "all_language_probs": probs,
        "transcription_options": opts,
        "vad_options": vad,
    }


def get_system_info() -> Dict[str, Any]:
    """Gather hardware, CUDA, compute types, and faster-whisper runtime details."""
    cuda_count = 0
    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0

    gpus: List[Dict[str, str]] = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader"],
                text=True,
                timeout=3,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    gpus.append(
                        {
                            "index": parts[0],
                            "name": parts[1],
                            "memory_total": parts[2],
                            "memory_free": parts[3],
                        }
                    )
        except Exception:
            pass

    cpu_compute = sorted(ctranslate2.get_supported_compute_types("cpu"))
    cuda_compute: List[str] = []
    if cuda_count > 0:
        try:
            cuda_compute = sorted(ctranslate2.get_supported_compute_types("cuda"))
        except Exception:
            cuda_compute = []

    return {
        "faster_whisper_version": getattr(faster_whisper, "__version__", "unknown"),
        "ctranslate2_version": getattr(ctranslate2, "__version__", "unknown"),
        "cuda_device_count": cuda_count,
        "gpus": gpus,
        "cpu_count": os.cpu_count() or 1,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "ffplay_available": shutil.which("ffplay") is not None,
        "supported_compute_types": {
            "cpu": ["default", *cpu_compute],
            "cuda": ["default", *cuda_compute] if cuda_compute else [],
            "auto": ["default", *(cuda_compute or cpu_compute)],
        },
        "languages": list(_LANGUAGE_CODES),
        "output_formats": list(SUPPORTED_FORMATS),
    }
