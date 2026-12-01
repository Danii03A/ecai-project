import time
import subprocess
import sys
from moonshine_voice import MicTranscriber, ModelArch

def show_line(line):
    text = line.text

    print(f'\n{text}')
    print(f'Finalization latency: {line.last_transcription_latency_ms} ms')

    subprocess.run(
        [sys.executable, "predict_intent.py", text],
        check=False
    )

    # Capture the result and do things. Non ho voglia di implementare


mic = (
    MicTranscriber()
    .language('en')
    .model_arch(ModelArch.TINY_STREAMING)
    .update_interval(1)
    .samplerate(44100)
    .blocksize(1048)
    .on_line(show_line)
)

mic.load() #download model weights
with mic:
    mic.start()
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        mic.stop()