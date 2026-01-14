from pathlib import Path
import math
import torch
import numpy as np
import torchaudio
from torch.utils.data import Dataset
from typing import Any, Optional, List, Dict, Tuple
from src.data_util.RawBoost import ISD_additive_noise, LnL_convolutive_noise, SSI_additive_noise, normWav

# def _load_audio_torchcodec(path: Path) -> Tuple[torch.Tensor, int]:
#     try:
#         from torchcodec.decoders import AudioDecoder
#     except ImportError as exc:
#         raise ImportError(
#             "torchcodec is required for audio decoding. Please install it to use TorchCodec decoding."
#         ) from exc

#     decoder = AudioDecoder(str(path))
#     decoded = decoder.decode()
#     if isinstance(decoded, tuple) and len(decoded) == 2:
#         audio, sample_rate = decoded
#     else:
#         audio = decoded
#         sample_rate = getattr(decoder, "sample_rate", None)
#     if sample_rate is None:
#         raise RuntimeError("TorchCodec decoder did not provide a sample rate.")

#     if audio.ndim == 1:
#         audio = audio.unsqueeze(0)
#     elif audio.ndim == 2:
#         # TorchCodec commonly returns (T, C); convert to (C, T)
#         if audio.shape[0] >= audio.shape[1]:
#             audio = audio.transpose(0, 1)
#     else:
#         raise RuntimeError(f"Unexpected audio tensor shape: {audio.shape}")

#     return audio, int(sample_rate)

def process_Rawboost_feature(feature, sr, args, algo):
    """
    Apply RawBoost augmentation to the feature (waveform).
    """
    # Data process by Convolutive noise (1st algo)
    if algo == 1:
        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin,
                                        args.maxBiasLinNonLin, sr)

    # Data process by Impulsive noise (2nd algo)
    elif algo == 2:
        feature = ISD_additive_noise(feature, args.P, args.g_sd)

    # Data process by coloured additive noise (3rd algo)
    elif algo == 3:
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF, args.maxF, args.minBW,
                                     args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by all 3 algo. together in series (1+2+3)
    elif algo == 4:
        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin,
                                        args.maxBiasLinNonLin, sr)
        feature = ISD_additive_noise(feature, args.P, args.g_sd)
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF, args.maxF, args.minBW,
                                     args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by 1st two algo. together in series (1+2)
    elif algo == 5:
        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin,
                                        args.maxBiasLinNonLin, sr)
        feature = ISD_additive_noise(feature, args.P, args.g_sd)

    # Data process by 1st and 3rd algo. together in series (1+3)
    elif algo == 6:
        feature = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                        args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin,
                                        args.maxBiasLinNonLin, sr)
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF, args.maxF, args.minBW,
                                     args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by 2nd and 3rd algo. together in series (2+3)
    elif algo == 7:
        feature = ISD_additive_noise(feature, args.P, args.g_sd)
        feature = SSI_additive_noise(feature, args.SNRmin, args.SNRmax, args.nBands, args.minF, args.maxF, args.minBW,
                                     args.maxBW, args.minCoeff, args.maxCoeff, args.minG, args.maxG, sr)

    # Data process by 1st two algo. together in Parallel (1||2)
    elif algo == 8:
        feature1 = LnL_convolutive_noise(feature, args.N_f, args.nBands, args.minF, args.maxF, args.minBW, args.maxBW,
                                         args.minCoeff, args.maxCoeff, args.minG, args.maxG, args.minBiasLinNonLin,
                                         args.maxBiasLinNonLin, sr)
        feature2 = ISD_additive_noise(feature, args.P, args.g_sd)

        feature_para = feature1 + feature2
        feature = normWav(feature_para, 0)  # normalized resultant waveform

    return feature

class PartailspoofDataset(Dataset):
    """
    Dataset for PartialSpoof dataset.
    
    Expected directory structure:
    datasets/
        train/
            con_wav/
            train.lst
        dev/
            con_wav/
            dev.lst
        eval/
            con_wav/
            eval.lst
        protocols/
            ASVspoof2019_LA_cm_protocols/
                ASVspoof2019.LA.cm.train.trn.txt
                ASVspoof2019.LA.cm.dev.trl.txt
                ASVspoof2019.LA.cm.eval.trl.txt
            PartialSpoof_LA_cm_protocols/
                PartialSpoof.LA.cm.train.trn.txt
                PartialSpoof.LA.cm.dev.trl.txt
                PartialSpoof.LA.cm.eval.trl.txt
        segment_labels/
            train_seglab_{resolution}.npy
        vad/
            train/
            dev/
            eval/

    segment_labels contain different time resolution (1ms, 2ms, 4ms, 8ms, 16ms, 32ms, 64 ms) label for both sets.
    """
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        segment: List[float] = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64],
        sample_rate: int = 16000,
        target_length_sec: float = 5.0,
        repeat_pad: bool = False,
        use_rawboost: bool = False,
        rawboost_algo: int = 0,
        args = None,
    ):
        """
        Args:
            root_dir: Path to PartialSpoof directory
            split: One of 'train', 'dev', or 'eval'
            segment: List of segment resolutions in seconds (e.g., [0.01, 0.02, ...])
            sample_rate: Target sample rate (default: 16000)
            target_length_sec: Target audio length in seconds (default: 5.0)
            repeat_pad: If True, repeat audio to fill target length; if False, zero-pad
            use_rawboost: If True, apply RawBoost augmentation (only for train split)
            rawboost_algo: RawBoost algorithm number (1-8, 0 = no augmentation)
            args: Configuration object containing RawBoost parameters (from config or argparse)
        """
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split = split
        self.sample_rate = sample_rate
        self.target_length_sec = target_length_sec
        self.target_length = int(sample_rate * target_length_sec)
        self.repeat_pad = repeat_pad
        self.use_rawboost = use_rawboost and (split == "train")
        self.rawboost_algo = rawboost_algo if self.use_rawboost else 0
        self.segment = segment
        
        self.samples = []
        self.segment_labels_dict = {}
        self.labels_map = {}

        self.audio_dir = self.root_dir / split / "con_wav"
        protocol_file = self.root_dir / "protocols" / "PartialSpoof_LA_cm_protocols" / f"PartialSpoof.LA.cm.{split}.trl.txt"
        # Load protocol file for utterance labels (spoof=0, bonafide=1)
        if protocol_file.exists():
            with open(protocol_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        speaker_id, audio_name, _, spoof_type, key = parts[:5]
                        utt_label = 1 if key == "bonafide" else 0  # 0: spoof, 1: bona fide
                    audio_path = self.audio_dir / f"{audio_name}.wav"
                    self.samples.append({
                        "audio_path": audio_path,
                        "utt_label": utt_label,
                        "speaker_id": speaker_id,
                        "spoof_type": spoof_type,
                        "audio_name": audio_name,
                    })

        # Load segment labels for all resolutions
        for seg in segment:
            seg_ms = int(seg * 1000)
            label_path = self.root_dir / f"segment_labels" / f"{split}_seglab_{seg}.npy"
            if label_path.exists():
                obj = np.load(label_path, allow_pickle=True).item()
                self.segment_labels_dict[seg_ms] = obj
            else:
                raise FileNotFoundError(f"Segment label file not found: {label_path}")
        
        # Load file list
        lst_path = self.root_dir / split / f"{split}.lst"
        try:
            with open(lst_path, 'r') as f:
                file_list = [line.strip() for line in f.readlines()]
        except FileNotFoundError:
            raise FileNotFoundError(f"File list not found: {lst_path}")
        
        # Add seg labels from self.segment_labels_dict to samples
        for sample in self.samples:
            audio_name = sample['audio_name']
            for seg in segment:
                seg_ms = int(seg * 1000)
                seg_key = f'seg_label_{seg_ms}ms'
                if seg_ms in self.segment_labels_dict:
                    seg_labels_obj = self.segment_labels_dict[seg_ms]
                    if audio_name in seg_labels_obj:
                        sample[seg_key] = seg_labels_obj[audio_name]
                    else:
                        sample[seg_key] = None
                else:
                    sample[seg_key] = None

        # Setup RawBoost parameters if needed
        self.rawboost_args = self._setup_rawboost_args(args) if self.use_rawboost else None 
    

    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int, int]:
        """
        Args:
            index: Index of sample
        
        Returns:
            waveform: Tensor of shape (target_length,)
            length: Actual length of waveform (before padding)
            label: Class label (0=spoof, 1=bona fide)
        """
        sample = self.samples[index]
        wav_path = sample['audio_path']
        utt_label = sample['utt_label']
        seg_labels = {seg: sample[f'seg_label_{int(seg * 1000)}ms'] for seg in self.segment}
        
        # Load audio with TorchCodec
        waveform, orig_sr = torchaudio.load(wav_path)
        
        # Resample if necessary
        if orig_sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(orig_sr, self.sample_rate)
            waveform = resampler(waveform)
            # Update sr for RawBoost
            orig_sr = self.sample_rate
        
         # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Apply RawBoost
        if self.rawboost_algo > 0 and self.rawboost_args is not None:
            # Convert to numpy 1D
            waveform_np = waveform.squeeze(0).numpy()
            
            # Apply RawBoost
            # Note: process_Rawboost_feature expects 1D numpy array
            waveform_np = process_Rawboost_feature(waveform_np, orig_sr, self.rawboost_args, self.rawboost_algo)
            
            # Convert back to tensor [1, T]
            waveform = torch.from_numpy(waveform_np).unsqueeze(0).float()
        
        # Squeeze channel dimension
        waveform = waveform.squeeze(0)
        
        # Truncate or pad to target_length
        current_length = waveform.shape[0]
        
        if current_length > self.target_length:
            # Truncate to target length
            waveform = waveform[:self.target_length]
        elif current_length < self.target_length:
            # Pad to target length
            if self.repeat_pad:
                # Repeat the audio to fill the target length
                num_repeats = (self.target_length // current_length) + 1
                waveform = waveform.repeat(num_repeats)[:self.target_length]
                # Repeat segment labels to match the repeated waveform length
                for seg in self.segment:
                    seg_label = seg_labels.get(seg)
                    if seg_label is None:
                        continue
                    seg_label = np.asarray(seg_label)
                    if seg_label.size == 0:
                        continue
                    label_target_len = int(math.ceil(self.target_length / (seg * self.sample_rate)))
                    seg_labels[seg] = np.resize(seg_label, label_target_len)
            else:
                # Zero-pad to target length
                padding = self.target_length - current_length
                waveform = torch.nn.functional.pad(waveform, (0, padding))
        
        length = waveform.shape[0]

        
        return waveform, length, utt_label, seg_labels
    
    def _setup_rawboost_args(self, args):
        """
        Setup RawBoost parameters from configuration args.
        
        Args:
            args: Configuration object (SimpleNamespace or argparse.Namespace) containing RawBoost parameters
        
        Returns:
            RawBoostArgs object with parameters from config
        """
        class RawBoostArgs:
            def __init__(self):
                pass
        
        rawboost_args = RawBoostArgs()
        
        # Extract RawBoost parameters from args if provided
        if args is not None:
            # Convolutive noise parameters (algo 1)
            rawboost_args.N_f = getattr(args, 'N_f', 5)
            rawboost_args.nBands = getattr(args, 'nBands', 5)
            rawboost_args.minF = getattr(args, 'minF', 20)
            rawboost_args.maxF = getattr(args, 'maxF', 8000)
            rawboost_args.minBW = getattr(args, 'minBW', 100)
            rawboost_args.maxBW = getattr(args, 'maxBW', 1000)
            rawboost_args.minCoeff = getattr(args, 'minCoeff', 10)
            rawboost_args.maxCoeff = getattr(args, 'maxCoeff', 100)
            rawboost_args.minG = getattr(args, 'minG', 0)
            rawboost_args.maxG = getattr(args, 'maxG', 0)
            rawboost_args.minBiasLinNonLin = getattr(args, 'minBiasLinNonLin', 5)
            rawboost_args.maxBiasLinNonLin = getattr(args, 'maxBiasLinNonLin', 20)
            
            # Impulsive noise parameters (algo 2)
            rawboost_args.P = getattr(args, 'P', 10)
            rawboost_args.g_sd = getattr(args, 'g_sd', 2)
            
            # SSI noise parameters (algo 3)
            rawboost_args.SNRmin = getattr(args, 'SNRmin', 10)
            rawboost_args.SNRmax = getattr(args, 'SNRmax', 40)
        else:
            # Use default values if args not provided
            rawboost_args.N_f = 5
            rawboost_args.nBands = 5
            rawboost_args.minF = 20
            rawboost_args.maxF = 8000
            rawboost_args.minBW = 100
            rawboost_args.maxBW = 1000
            rawboost_args.minCoeff = 10
            rawboost_args.maxCoeff = 100
            rawboost_args.minG = 0
            rawboost_args.maxG = 0
            rawboost_args.minBiasLinNonLin = 5
            rawboost_args.maxBiasLinNonLin = 20
            rawboost_args.P = 10
            rawboost_args.g_sd = 2
            rawboost_args.SNRmin = 10
            rawboost_args.SNRmax = 40
        
        return rawboost_args
    

def collate_fn(batch):
    """
    Custom collate function to handle variable-length audio.
    
    Args:
        batch: List of (waveform, length, label) tuples
    
    Returns:
        waveforms: Padded batch of waveforms [batch_size, max_length]
        lengths: Tensor of actual lengths [batch_size]
        labels: Tensor of labels [batch_size]
        seg_labels_batch: List of seg_labels dicts (one dict per sample) or None
    """
    waveforms, lengths, labels, segs = zip(*batch)

    # Find max length in batch
    max_length = max(lengths)
    
    # Pad waveforms
    padded_waveforms = []
    for waveform in waveforms:
        if waveform.shape[0] < max_length:
            padding = max_length - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        padded_waveforms.append(waveform)
    
    # Stack into batch
    waveforms_batch = torch.stack(padded_waveforms, dim=0)
    lengths_batch = torch.tensor(lengths, dtype=torch.long)
    labels_batch = torch.tensor(labels, dtype=torch.long)
    seg_labels_batch = list(segs)

    # Convert seg labels into padded tensors per resolution
    seg_label_tensors = {}
    if seg_labels_batch:
        seg_keys = list(seg_labels_batch[0].keys())
        for seg in seg_keys:
            max_label_len = 0
            for seg_dict in seg_labels_batch:
                seg_label = seg_dict.get(seg)
                if seg_label is None:
                    continue
                seg_label = np.asarray(seg_label)
                if seg_label.size > max_label_len:
                    max_label_len = seg_label.size
            if max_label_len == 0:
                continue
            labels_tensor = torch.full(
                (len(seg_labels_batch), max_label_len),
                fill_value=-100,
                dtype=torch.long
            )
            for i, seg_dict in enumerate(seg_labels_batch):
                seg_label = seg_dict.get(seg)
                if seg_label is None:
                    continue
                seg_label = torch.as_tensor(np.asarray(seg_label).astype(np.int64), dtype=torch.long)
                if seg_label.numel() == 0:
                    continue
                use_len = min(max_label_len, seg_label.numel())
                labels_tensor[i, :use_len] = seg_label[:use_len]
            seg_label_tensors[seg] = labels_tensor

    return waveforms_batch, lengths_batch, labels_batch, seg_label_tensors
