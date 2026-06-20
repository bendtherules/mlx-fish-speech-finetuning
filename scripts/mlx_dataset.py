import os
import random
import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model
from mlx_audio.utils import load_audio
from mlx_audio.tts.models.fish_qwen3_omni.prompt import (
    Conversation,
    Message,
    TextPart,
    VQPart,
)


class FishSpeechDataset:
    """Encodes (audio, text) pairs into full dual-AR training sequences.

    Each sample becomes the exact token layout the model sees at inference
    when generating WITHOUT a reference clip:

        <|im_start|>system\nconvert the provided text to speech<|im_end|>\n
        <|im_start|>user\n{text}<|im_end|>\n
        <|im_start|>assistant\n<|voice|>{VQ frames}<|im_end|>\n

    Returns (num_codebooks + 1, seq_len) int32 arrays. Row 0 holds text +
    semantic tokens, rows 1..C hold the codec codebooks at VQ positions.

    Unlike the previous version, slow-AR hidden states are NOT precomputed:
    the slow model must stay trainable, so the full sequence is fed through
    it on every training step.
    """

    def __init__(
        self,
        list_file: str,
        model_path: str,
        dataset_dir: str = "",
        speaker_tag: bool = False,
        max_seq_len: int = 2048,
    ):
        self.list_file = list_file
        self.model_path = model_path
        self.dataset_dir = dataset_dir
        self.speaker_tag = speaker_tag
        self.max_seq_len_cap = max_seq_len

        print(f"[Dataset] Loading model from {model_path}...")
        self.model = load_model(model_path)
        self.tokenizer = self.model.tokenizer
        self.codec = self.model.codec

        self.samples = []
        self._load_list()

        # Each entry: (encoded (C+1, T) int32, supervise_from int)
        self.processed_samples = []
        self.lengths = []
        self._pre_cache_samples()

    def _load_list(self):
        with open(self.list_file, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line or "|" not in line:
                    continue
                parts = line.split("|")
                if len(parts) != 4:
                    print(f"[Dataset] Skipping malformed line {line_no}: {line[:80]}")
                    continue
                audio_path, speaker, lang, text = parts
                text = text.strip()
                if not text:
                    print(f"[Dataset] Skipping line {line_no}: empty transcription")
                    continue

                if self.dataset_dir and not os.path.isabs(audio_path):
                    audio_path = os.path.join(self.dataset_dir, audio_path)

                self.samples.append(
                    {
                        "audio_path": audio_path,
                        "speaker": speaker,
                        "lang": lang,
                        "text": text,
                    }
                )
        print(f"[Dataset] Loaded {len(self.samples)} sample definitions from {self.list_file}")

    def _build_conversation(self, text: str, codes: mx.array) -> Conversation:
        conv = Conversation()
        conv.append(
            Message(
                role="system",
                parts=[TextPart("convert the provided text to speech")],
                add_im_start=True,
                add_im_end=True,
            )
        )
        user_text = f"<|speaker:0|>{text}" if self.speaker_tag else text
        conv.append(
            Message(
                role="user",
                parts=[TextPart(user_text)],
                add_im_start=True,
                add_im_end=True,
            )
        )
        conv.append(
            Message(
                role="assistant",
                parts=[VQPart(codes)],
                modality="voice",
                add_im_start=True,
                add_im_end=True,
            )
        )
        return conv

    def _pre_cache_samples(self):
        import concurrent.futures

        sample_rate = self.model.config.sample_rate
        print(f"[Dataset] Pre-loading and resampling {len(self.samples)} audio files to {sample_rate} Hz...")

        def load_single_audio(sample):
            audio = load_audio(sample["audio_path"], sample_rate=sample_rate)
            if audio is None:
                return None
            import pyloudnorm as pyln
            import numpy as np
            audio_np = np.array(audio)
            meter = pyln.Meter(sample_rate)
            try:
                loudness = meter.integrated_loudness(audio_np)
                if not np.isinf(loudness) and not np.isnan(loudness):
                    audio_np = pyln.normalize.loudness(audio_np, loudness, -23.0)
                    # Prevent clipping
                    max_peak = np.max(np.abs(audio_np))
                    if max_peak > 0.99:
                        audio_np = audio_np / max_peak * 0.99
            except Exception as e:
                print(f"[Dataset] Warning: LUFS normalization failed for {sample['audio_path']}: {e}")
            return mx.array(audio_np)

        sem_start = self.model.config.semantic_start_token_id
        sem_end = self.model.config.semantic_end_token_id

        print("[Dataset] Loading, encoding audio, and building training sequences...")
        skipped_long = 0
        for i, sample in enumerate(self.samples):
            try:
                audio = load_single_audio(sample)
                if audio is None:
                    continue
                # Codec expects shape (batch, channels, num_samples)
                indices, feature_lengths = self.codec.encode(audio[None, None, :])
                length = int(feature_lengths[0].item())
                codes = indices[0, :, :length]  # (num_codebooks, frames)

                conv = self._build_conversation(sample["text"], codes)
                encoded = conv.encode_for_inference(
                    self.tokenizer, self.model.model.num_codebooks
                )
                encoded = encoded.astype(mx.int32)
                mx.eval(encoded)

                if encoded.shape[1] > self.max_seq_len_cap:
                    skipped_long += 1
                    continue

                row0 = np.array(encoded[0])
                sem_positions = np.nonzero((row0 >= sem_start) & (row0 <= sem_end))[0]
                if sem_positions.size == 0:
                    print(f"[Dataset] Skipping sample {i}: no semantic tokens after encoding")
                    continue
                supervise_from = int(sem_positions[0])

                self.processed_samples.append((encoded, supervise_from))
                self.lengths.append(encoded.shape[1])

                if (i + 1) % 25 == 0:
                    mx.clear_cache()
            except Exception as e:
                print(f"[Dataset] Error encoding sample {i} ({sample['audio_path']}): {e}")

        if skipped_long:
            print(f"[Dataset] Skipped {skipped_long} samples longer than {self.max_seq_len_cap} tokens")
        print(f"[Dataset] Pre-cached {len(self.processed_samples)} / {len(self.samples)} samples successfully.")
        if self.lengths:
            print(
                f"[Dataset] Sequence lengths: min={min(self.lengths)}, "
                f"max={max(self.lengths)}, mean={sum(self.lengths) / len(self.lengths):.0f}"
            )

        # Codec is only needed for encoding; the dual-AR model stays loaded for training.
        print("[Dataset] Releasing codec to reclaim unified memory...")
        self.model.codec = None
        self.codec = None
        import gc

        gc.collect()
        mx.clear_cache()

    def __len__(self):
        return len(self.processed_samples)

    def process_sample(self, idx):
        return self.processed_samples[idx]


def collate_fn(batch, pad_multiple: int = 32):
    """batch: list of (encoded (C+1, T) int32, supervise_from int).

    Pads on the RIGHT to the batch max (rounded up to pad_multiple) and returns:
      batch_input     (B, C+1, max_len) int32
      attention_mask  (B, max_len) float32   1=real token, 0=pad
      supervise_from  (B,) int32             first semantic-token index per sample
    """
    raw_max_len = max(sample[0].shape[1] for sample in batch)
    max_len = ((raw_max_len + pad_multiple - 1) // pad_multiple) * pad_multiple
    num_rows = batch[0][0].shape[0]

    padded_batch = []
    attention_mask = []
    supervise_from = []

    for encoded, sup_from in batch:
        seq_len = encoded.shape[1]
        pad_len = max_len - seq_len
        if pad_len > 0:
            padding = mx.zeros((num_rows, pad_len), dtype=mx.int32)
            padded = mx.concatenate([encoded, padding], axis=1)
            mask = mx.concatenate(
                [mx.ones(seq_len, dtype=mx.float32), mx.zeros(pad_len, dtype=mx.float32)]
            )
        else:
            padded = encoded
            mask = mx.ones(seq_len, dtype=mx.float32)

        padded_batch.append(padded[None, :, :])
        attention_mask.append(mask[None, :])
        supervise_from.append(sup_from)

    batch_input = mx.concatenate(padded_batch, axis=0)
    attention_mask = mx.concatenate(attention_mask, axis=0)
    supervise_from = mx.array(supervise_from, dtype=mx.int32)
    mx.eval(batch_input, attention_mask, supervise_from)
    return batch_input, attention_mask, supervise_from


class DataLoader:
    """Length-grouped batching: batches are built from similar-length samples
    (less padding waste), then batch order is shuffled each epoch."""

    def __init__(self, dataset, batch_size=4, shuffle=True, indices=None):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = list(indices) if indices is not None else list(range(len(dataset)))

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            # Sort by length with jitter so batch composition varies per epoch
            order = sorted(
                self.indices,
                key=lambda i: self.dataset.lengths[i] + random.uniform(0, 16),
            )
        else:
            order = list(self.indices)

        batches = [
            order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)
        ]
        if self.shuffle:
            random.shuffle(batches)

        for batch_idx in batches:
            batch_data = [self.dataset.process_sample(i) for i in batch_idx]
            yield collate_fn(batch_data)
