import asyncio
import os
import tempfile
import time

import edge_tts
import pygame.mixer


class TTSClient:
    def __init__(self, voice: str = "en-US-JennyNeural") -> None:
        self.voice = voice
        pygame.mixer.init()

    async def save_audio(self, text: str, output_path: str) -> str:
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(output_path)
        return output_path

    async def speak_async(self, text: str) -> None:
        path = os.path.join(
            tempfile.gettempdir(), f"tts_{time.time_ns()}.mp3"
        )
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(path)
        await asyncio.to_thread(self._play_mp3, path)
        try:
            os.remove(path)
        except OSError:
            pass

    @staticmethod
    def _play_mp3(path: str) -> None:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            time.sleep(0.05)
