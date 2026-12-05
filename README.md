# Faster Whisper Studio

Interface gráfica desktop nativa (**PyQt5**) para o **faster-whisper** (`1.2.1` + `CTranslate2`), rodando 100% localmente sem servidor backend ou navegador.

## Recursos

- **Estúdio de Transcrição**: arraste e solte áudio/vídeo ou selecione pelo explorador de arquivos, reprodução integrada via `ffplay` ao clicar nos timestamps, atualização em tempo real dos segmentos e presets rápidos.
- **Gerenciador de Modelos**: lista os 19 modelos oficiais + repositórios customizados do Hugging Face, mostra uso em disco, permite baixar, carregar na memória, descarregar (liberar VRAM) e excluir do cache local, expondo todas as flags de `WhisperModel.__init__`.
- **Tipos de Output**: `TXT` (com ou sem timestamps), `SRT`, `VTT`, `JSON`, `TSV` e `LRC`, com visualização instantânea, cópia rápida, salvamento individual, pacote `.zip` e auto-salvamento em pasta.
- **Todas as Flags Organizadas**: todas as flags de `WhisperModel.transcribe`, `BatchedInferencePipeline.transcribe` e `VadOptions` divididas em 6 categorias com busca instantânea, destaque para flags alteradas e restauração para o padrão.

## Como iniciar

```bash
/home/pedro/.gemini/antigravity/scratch/faster-whisper-studio/launch.sh
```

Ou diretamente:

```bash
python3 /home/pedro/.gemini/antigravity/scratch/faster-whisper-studio/app.py
```
