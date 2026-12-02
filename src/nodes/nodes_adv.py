# -*- coding: utf-8 -*-
# Copyright (c) 2025 Salvador E. Tropea
# Copyright (c) 2025 Instituto Nacional de Tecnologïa Industrial
# License: CC BY-NC-SA 4.0
# Project: ComfyUI-Float_Optimized
# ###############################################################################################################
# Advanced nodes
# ###############################################################################################################
import logging
import math
import numpy as np
from seconohe.torch import model_to_target
import torch
import torch.nn.functional as F
from torchdiffeq import odeint
# from tqdm import tqdm
from typing import List, Dict  # , NewType
# ComfyUI
import comfy.utils

from . import NODES_NAME, EMOTIONS, TORCHDIFFEQ_FIXED_STEP_SOLVERS
from .options.base_options import BaseOptions
from .utils.image import img_tensor_2_np_array, process_img
from .generate import InferenceAgent
from .models.float.FMT import FlowMatchingTransformer
from .models.misc import CHANNELS_MAP

BASE_CATEGORY = "FLOAT/Advanced"
RGBA_CONVERSION_STRATEGIES = [
    "blend_with_color",
    "discard_alpha",
    "replace_with_color"
]
logger = logging.getLogger(f"{NODES_NAME}.nodes_vadv")
SUFFIX = "(Ad)"


class FloatImageFaceAlign:
    @classmethod
    def INPUT_TYPES(cls):
        # The list of valid, discrete sizes from the model's channel map.
        # We can't make the widget a dropdown, but we can use this to set sensible min/max.
        valid_sizes_from_map = sorted(list(CHANNELS_MAP.keys()))

        # Filter for common practical sizes for the widget's range.
        practical_sizes = [s for s in valid_sizes_from_map if s >= 64]

        # Get the default size from BaseOptions
        default_size = BaseOptions.input_size

        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image containing at least one face"
                }),
                "face_margin": ("FLOAT", {
                    "default": 1.6,
                    "min": 1.2,
                    "max": 2.0,
                    "step": 0.1,
                    "tooltip": "Margin around the face, 1.6 means 60 % extra margin"
                }),
                "rgba_conversion": (RGBA_CONVERSION_STRATEGIES, {
                    "default": "blend_with_color",
                    "tooltip": "Strategy used to convert images with transparency"
                }),
                "bkg_color_hex": ("STRING", {
                    "default": "#000000",  # Black
                    # Only used for "blend_with_color" and "replace_with_color"
                    "tooltip": "Color used for the 'blend_with_color' and 'replace_with_color' strategies"
                }),
            },
            "optional": {
                "size": ("INT", {
                    "default": default_size,
                    "min": min(practical_sizes) if practical_sizes else 64,
                    "max": max(practical_sizes) if practical_sizes else 1024,
                    "step": 64,  # A common step for power-of-2-like image sizes
                    "tooltip": "Size for the square containing the face"
                }),
                "index": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 14,
                    "tooltip": "Which face to use when more than one is detected"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "BBOX")
    RETURN_NAMES = ("image", "bboxes")
    FUNCTION = "process"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Crops Crops to face, resizes, and handles RGBA to RGB conversion."
    UNIQUE_NAME = "FloatImageFaceAlign"
    DISPLAY_NAME = "Face Align for FLOAT"

    def process(self, image, face_margin, rgba_conversion, bkg_color_hex, size=None, index=1):
        # Defensive, should be the default
        sz = size if size is not None else BaseOptions.input_size
        # Validate that the provided size is one of the valid ones from CHANNELS_MAP
        if sz not in CHANNELS_MAP:
            logger.warning(f"Provided size {sz} is not a standard size in CHANNELS_MAP. "
                           f"This may cause issues with downstream nodes like the Encoder. "
                           f"Valid sizes are: {sorted(list(CHANNELS_MAP.keys()))}")
        logger.debug(f"FloatImageFaceAlign input_size: {sz}")

        # Defensive: ensure the tensor shape is as documented
        # Should be redundant
        if image.ndim == 3:
            logger.warning("Missing batch size")
            image = image.unsqueeze(0)
        if image.ndim != 4:
            msg = f"Image shape is incorrect {image.shape}"
            logger.error(msg)
            raise ValueError(msg)

        batch_size = image.shape[0]
        ret = torch.empty((batch_size, sz, sz, 3), dtype=torch.float32, device=image.device)
        bboxes_list = []
        for b in range(batch_size):
            np_array_image = img_tensor_2_np_array(image[b], rgba_conversion, bkg_color_hex)
            crop_image_np, bbox = process_img(np_array_image, sz, face_margin, index=index)
            bboxes_list.append(bbox)
            ret[b] = torch.from_numpy(crop_image_np.astype(np.float32) / 255.0).to(image.device)

        return (ret, bboxes_list)


class FloatAdvancedParameters:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "r_cfg_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 1.0,
                    "step": 0.1
                }),
                "attention_window": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 10,  # Practical maximum
                    "step": 1,
                    "display": "number"
                }),
                "audio_dropout_prob": ("FLOAT", {
                    "default": 0.1,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "display": "number"
                }),
                "ref_dropout_prob": ("FLOAT", {
                    "default": 0.1,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "display": "number"
                }),
                "emotion_dropout_prob": ("FLOAT", {
                    "default": 0.1,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "display": "number"
                }),
                "ode_atol": ("FLOAT", {  # Represent as float, can use scientific notation in input
                    "default": 1e-5,
                    "min": 1e-9,    # Practical minimum for tolerance
                    "max": 1e-1,    # Practical maximum for tolerance
                    "step": 1e-6,   # Adjust step for fine control
                    "display": "number",
                    "precision": 9  # Number of decimal places for display if needed
                }),
                "ode_rtol": ("FLOAT", {
                    "default": 1e-5,
                    "min": 1e-9,
                    "max": 1e-1,
                    "step": 1e-6,
                    "display": "number",
                    "precision": 9
                }),
                "nfe": ("INT", {  # Number of Function Evaluations
                    "default": 10,
                    "min": 1,
                    "max": 1000,  # Practical maximum
                    "step": 1,
                    "display": "number"
                }),
                "torchdiffeq_ode_method": (TORCHDIFFEQ_FIXED_STEP_SOLVERS, {
                    "default": "euler"
                }),
                "face_margin": ("FLOAT", {
                    "default": 1.6,
                    "min": 1.2,
                    "max": 2.0,
                    "step": 0.1,
                    "display": "number"
                }),
                "rgba_conversion": (RGBA_CONVERSION_STRATEGIES, {"default": "blend_with_color"}),
                "bkg_color_hex": ("STRING", {
                    "default": "#000000",  # Black
                    # Only used for "blend_with_color" and "replace_with_color"
                }),
            }
        }

    RETURN_TYPES = ("ADV_FLOAT_DICT",)
    RETURN_NAMES = ("advanced_options",)
    FUNCTION = "get_options"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "FLOAT Advanced Options"
    UNIQUE_NAME = "FloatAdvancedParameters"
    DISPLAY_NAME = "FLOAT Advanced Options"

    def get_options(self, r_cfg_scale, attention_window, audio_dropout_prob, ref_dropout_prob, emotion_dropout_prob,
                    ode_atol, ode_rtol, nfe, torchdiffeq_ode_method, face_margin, rgba_conversion, bkg_color_hex):

        options_dict = {
            "r_cfg_scale": r_cfg_scale,
            "attention_window": attention_window,
            "audio_dropout_prob": audio_dropout_prob,
            "ref_dropout_prob": ref_dropout_prob,
            "emotion_dropout_prob": emotion_dropout_prob,
            "ode_atol": ode_atol,
            "ode_rtol": ode_rtol,
            "nfe": nfe,
            "torchdiffeq_ode_method": torchdiffeq_ode_method,
            "face_margin": face_margin,
            "rgba_conversion": rgba_conversion,
            "bkg_color_hex": bkg_color_hex,
        }

        return (options_dict,)


class FloatEncodeImageToLatents:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ref_image": ("IMAGE",),  # ComfyUI standard image batch
                "float_pipe": ("FLOAT_PIPE",),
            }
        }

    # Define a unique string for the custom feats dictionary type
    RETURN_TYPES = ("FLOAT_APPEARANCE_PIPE", "TORCH_TENSOR", "FLOAT_PIPE")
    RETURN_NAMES = ("appearance_pipe (Ws→r)", "r_s_lambda_latent", "float_pipe")
    FUNCTION = "encode_image_batch"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Encodes a batch of reference images into FLOAT latents (Ws→r, r_s_lambda)."
    UNIQUE_NAME = "FloatEncodeImageToLatents"
    DISPLAY_NAME = "FLOAT Encode Image to Latents"

    def encode_image_batch(self, ref_image: torch.Tensor, float_pipe: InferenceAgent):
        agent = float_pipe
        opt = agent.opt  # Access options like input_size, input_nc, rank

        # --- Input Validation ---
        if not isinstance(ref_image, torch.Tensor):
            raise TypeError(f"Input 'ref_image' must be a torch.Tensor, got {type(ref_image)}")
        if ref_image.ndim != 4:
            raise ValueError(f"Input 'ref_image' must be a 4D tensor (B, H, W, C), got {ref_image.ndim}D.")

        batch_size, height, width, channels = ref_image.shape

        if height != opt.input_size or width != opt.input_size:
            raise ValueError(f"Input images must be {opt.input_size}x{opt.input_size}. "
                             f"Got {height}x{width}.")
        if channels != opt.input_nc:  # opt.input_nc is typically 3 (RGB)
            raise ValueError(f"Input images must be RGB (channels={opt.input_nc}). "
                             f"Got {channels} channels.")

        local_comfy_pbar = None
        original_agent_pbar_ref = None

        agent.G.cudnn_benchmark_setting = opt.cudnn_benchmark_enabled
        agent.G.target_device = opt.rank
        with model_to_target(logger, agent.G):
            try:
                # --- Progress Bar Handling for First Run of this specific component ---
                if agent.G.first_run:
                    num_encoder_layers = len(agent.G.motion_autoencoder.enc.net_app.convs)
                    # Progress per layer for the entire batch (PyTorch handles batching within conv layers)
                    local_comfy_pbar = comfy.utils.ProgressBar(num_encoder_layers)
                    if hasattr(agent.G, 'pbar'):
                        original_agent_pbar_ref = agent.G.pbar
                    agent.G.pbar = local_comfy_pbar
                    logger.info("First run: Using progress bar for image encoding.")

                # --- Image Preprocessing (ComfyUI IMAGE to Model Input) ---
                # Input: (B, H, W, C), float32, range [0,1]
                # Expected by model's encoder: (B, C, H, W), float32, range [-1,1]
                # - Permute C to be after B: (B, C, H, W)
                s_for_encoder = ref_image.permute(0, 3, 1, 2).contiguous()
                # - Normalize from [0,1] to [-1,1]
                s_for_encoder = (s_for_encoder * 2.0) - 1.0
                s_for_encoder = s_for_encoder.to(opt.rank)

                # --- Core Encoding Operation ---
                s_r, r_s_lambda, s_r_feats_list_gpu = agent.G.encode_image_into_latent(s_for_encoder)
                # s_r: (B, dim_w)
                # r_s_lambda: (B, dim_m)
                # s_r_feats_list_gpu: List of Tensors, each (B, C_feat, H_feat, W_feat)

                # --- Output Formatting ---
                r_s_lambda_latent_cpu = r_s_lambda.cpu()
                # Bundle s_r and s_r_feats into a single dictionary
                appearance_pipe = {
                    "h_source": s_r.cpu(),  # This is the s_r_latent, also known as wS→r
                    "feats": [feat.cpu() for feat in s_r_feats_list_gpu]
                }

                # This node does not set agent.G.first_run = False.
                # That should be handled by a node that completes the full pipeline
                # or if this component itself is considered fully "warmed up".
                return (appearance_pipe, r_s_lambda_latent_cpu, float_pipe)

            finally:
                # --- Restore Pbar State (if changed) ---
                if agent.G.first_run:  # Only if pbar could have been set
                    if hasattr(agent.G, 'pbar') and original_agent_pbar_ref is not None:
                        agent.G.pbar = original_agent_pbar_ref
                    elif hasattr(agent.G, 'pbar') and local_comfy_pbar is agent.G.pbar:
                        agent.G.pbar = None


class FloatGetIdentityReference:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "r_s_lambda_latent": ("TORCH_TENSOR",),
                "float_pipe": ("FLOAT_PIPE",),
            }
        }

    RETURN_TYPES = ("TORCH_TENSOR", "FLOAT_PIPE")
    RETURN_NAMES = ("r_s_latent (Wr→s)", "float_pipe")
    FUNCTION = "get_identity_reference_batch"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Derives the batched identity reference latent (r_s) from r_s_lambda."
    UNIQUE_NAME = "FloatGetIdentityReference"
    DISPLAY_NAME = "FLOAT Get Identity Reference"

    def get_identity_reference_batch(self, r_s_lambda_latent: torch.Tensor, float_pipe: InferenceAgent):
        agent = float_pipe
        opt = agent.opt

        # --- Input Validation ---
        if not isinstance(r_s_lambda_latent, torch.Tensor):
            raise TypeError(f"Input 'r_s_lambda_latent' must be a torch.Tensor, "
                            f"got {type(r_s_lambda_latent)}")
        # r_s_lambda is (B, dim_m), so 2D
        if r_s_lambda_latent.ndim != 2:
            raise ValueError(f"Input 'r_s_lambda_latent' must be a 2D tensor (Batch, DimM), "
                             f"got {r_s_lambda_latent.ndim}D.")
        if r_s_lambda_latent.shape[1] != opt.dim_m:
            raise ValueError(f"Dimension 1 of 'r_s_lambda_latent' should be opt.dim_m ({opt.dim_m}), "
                             f"got {r_s_lambda_latent.shape[1]}.")

        agent.G.motion_autoencoder.dec.target_device = opt.rank
        agent.G.motion_autoencoder.dec.cudnn_benchmark_setting = opt.cudnn_benchmark_enabled
        with model_to_target(logger, agent.G.motion_autoencoder.dec):
            r_s_lambda_dev = r_s_lambda_latent.to(opt.rank)

            # --- Core Operation ---
            # agent.G.motion_autoencoder.dec.direction() should handle a batch input for r_s_lambda.
            # If r_s_lambda_dev is (B, dim_m), then r_s_latent should be (B, style_dim)
            # where style_dim is derived from the weights of the Direction layer (512 in original code).
            r_s_latent_batch_gpu = agent.G.motion_autoencoder.dec.direction(r_s_lambda_dev)

            # --- Output Formatting ---
            r_s_latent_batch_cpu = r_s_latent_batch_gpu.cpu()

            return (r_s_latent_batch_cpu, float_pipe)


class FloatEncodeAudioToLatentWA:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "float_pipe": ("FLOAT_PIPE",),
                "audio": ("AUDIO",),
                # This FPS determines the video length, not the internal chunking
                "fps": ("FLOAT", {"default": 25.0, "min": 1.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("TORCH_TENSOR", "INT", "TORCH_TENSOR", "FLOAT_PIPE")
    RETURN_NAMES = ("wa_latent", "audio_num_frames", "processed_audio_features", "float_pipe")
    FUNCTION = "encode_audio_to_wa"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Resamples, preprocesses a batch of audio (uniform length), and encodes it into WA."
    UNIQUE_NAME = "FloatEncodeAudioToLatentWA"
    DISPLAY_NAME = "FLOAT Encode Audio to latent wa"

    def encode_audio_to_wa(self, float_pipe: InferenceAgent, audio: Dict, fps: float):
        agent = float_pipe
        opt = agent.opt

        if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
            raise TypeError("Input 'audio' must be a ComfyUI AUDIO dictionary.")
        if not isinstance(audio["waveform"], torch.Tensor):
            raise TypeError("audio['waveform'] must be a torch.Tensor.")

        input_waveform_batch = audio["waveform"]  # Expected Shape: (B, NumChannels, NumSamples)
        input_sample_rate = audio["sample_rate"]

        if input_waveform_batch.ndim == 2:  # (Channels, Samples) -> unsqueeze to (1, C, S)
            input_waveform_batch = input_waveform_batch.unsqueeze(0)
            logger.debug("Input audio waveform was 2D, unsqueezed to 3D for batch processing.")
        elif input_waveform_batch.ndim != 3:
            raise ValueError(f"audio['waveform'] must be 2D or 3D, got {input_waveform_batch.ndim}D.")

        batch_size = input_waveform_batch.shape[0]
        num_samples_input = input_waveform_batch.shape[2]  # Assuming uniform S

        processed_audio_features_list: List[torch.Tensor] = []

        logger.info(f"Preprocessing batch of {batch_size} audio clip(s) each with {num_samples_input} samples...")
        # Since default_aud_loader only processes the first item of a batch, we loop.
        for i in range(batch_size):
            current_waveform_for_loader = input_waveform_batch[i].unsqueeze(0)  # Shape: (1, NumChannels, NumSamples)

            single_audio_item_dict = {
                "waveform": current_waveform_for_loader,
                "sample_rate": input_sample_rate
            }

            # Output shape: (NumSamplesAfterPrep)
            processed_single_audio_cpu = agent.data_processor.default_aud_loader(single_audio_item_dict)
            processed_audio_features_list.append(processed_single_audio_cpu)

        # Stack into a batch: (BatchSize, NumSamplesAfterPrep)
        try:
            processed_audio_features_batched_cpu = torch.stack(processed_audio_features_list, dim=0)
        except RuntimeError as e:
            if "stack expects each tensor to be equal size" in str(e):
                raise RuntimeError(
                    "Failed to stack preprocessed audio clips due to varying lengths after "
                    "DataProcessor.default_aud_loader. This indicates that either the input audio "
                    "clips, despite having the same raw sample count, resulted in different processed lengths, "
                    "or default_aud_loader is not perfectly deterministic in length output for uniform inputs. "
                    "The input AUDIO batch must result in uniform processed lengths."
                ) from e
            raise e  # Re-raise other runtime errors

        num_samples_after_prep = processed_audio_features_batched_cpu.shape[1]

        # original_agent_opt_fps = opt.fps
        opt.fps = fps

        agent.G.audio_encoder.target_device = opt.rank
        agent.G.audio_encoder.cudnn_benchmark_setting = opt.cudnn_benchmark_enabled
        with model_to_target(logger, agent.G.audio_encoder):
            audio_on_device = processed_audio_features_batched_cpu.to(opt.rank)

            # Calculate Number of Frames based on the now uniform num_samples_after_prep
            audio_num_frames = math.ceil(num_samples_after_prep * opt.fps / opt.sampling_rate)
            logger.info(f"Common audio_num_frames for batch: {audio_num_frames} (from {num_samples_after_prep} "
                        f"processed audio samples, {opt.fps} video_fps, {opt.sampling_rate} audio_sr).")

            # Output shape: (BatchSize, audio_num_frames, DimW)
            wa_latent_gpu = agent.G.audio_encoder.inference(audio_on_device, seq_len=audio_num_frames)

            wa_latent_cpu = wa_latent_gpu.cpu()

            return (wa_latent_cpu, audio_num_frames, processed_audio_features_batched_cpu, float_pipe)


class FloatEncodeEmotionToLatentWE:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "processed_audio_features": ("TORCH_TENSOR",),  # Output from FloatEncodeAudioToLatentWA
                "float_pipe": ("FLOAT_PIPE",),
                "emotion": (EMOTIONS, {"default": "none"}),
            }
        }

    RETURN_TYPES = ("TORCH_TENSOR", "FLOAT_PIPE")
    RETURN_NAMES = ("we_latent", "float_pipe")
    FUNCTION = "encode_emotion_to_we"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Encodes emotion (from audio or specified) into the WE latent."
    UNIQUE_NAME = "FloatEncodeEmotionToLatentWE"
    DISPLAY_NAME = "FLOAT Encode Emotion to latent we"

    def encode_emotion_to_we(self, processed_audio_features: torch.Tensor, float_pipe: InferenceAgent, emotion: str):
        agent = float_pipe
        opt = agent.opt

        # --- Input Validation ---
        if not isinstance(processed_audio_features, torch.Tensor):
            raise TypeError(f"Input 'processed_audio_features' must be a torch.Tensor, "
                            f"got {type(processed_audio_features)}")
        # Expected shape: (B, NumSamplesAfterPrep)
        if processed_audio_features.ndim != 2:
            raise ValueError(f"Input 'processed_audio_features' must be a 2D tensor (Batch, NumSamples), "
                             f"got {processed_audio_features.ndim}D with shape {processed_audio_features.shape}.")

        batch_size = processed_audio_features.shape[0]

        agent.G.emotion_encoder.target_device = opt.rank
        agent.G.emotion_encoder.cudnn_benchmark_setting = opt.cudnn_benchmark_enabled
        with model_to_target(logger, agent.G.emotion_encoder):
            # emotion_encoder contains Wav2Vec2ForSpeechClassification model
            audio_on_device = processed_audio_features.to(opt.rank)

            device_for_one_hot = opt.rank  # Target device for one_hot tensor

            emo_label_lower = str(emotion).lower()
            emo_idx = agent.G.emotion_encoder.label2id.get(emo_label_lower, None)

            we_latent_gpu = None

            if emo_idx is None or emo_label_lower == "none":
                logger.info("Predicting emotion from audio batch.")
                # predict_emotion expects (B, NumSamples) and returns (B, NumClasses)
                # It calls self.wav2vec2_for_emotion.forward(a).logits
                # and then F.softmax(logits, dim=1)
                # Wav2Vec2ForSpeechClassification.forward should handle batch input.
                predicted_scores_batch = agent.G.emotion_encoder.predict_emotion(audio_on_device)  # (B, NumClasses)
                we_latent_gpu = predicted_scores_batch.unsqueeze(1)  # (B, 1, NumClasses)
            else:
                logger.info(f"Using specified emotion: {emotion} for batch size {batch_size}.")
                # Create a one-hot tensor for the specified emotion
                one_hot_single = F.one_hot(torch.tensor(emo_idx, device=device_for_one_hot),
                                           num_classes=opt.dim_e).float()  # (NumClasses)
                # Repeat for batch and add sequence dimension
                we_latent_gpu = one_hot_single.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1)  # (B, 1, NumClasses)

            # --- Output Formatting ---
            we_latent_cpu = we_latent_gpu.cpu()

            return (we_latent_cpu, float_pipe)


# This helper function encapsulates the core ODE sampling loop
def _perform_ode_sampling_loop(
        fmt_model: FlowMatchingTransformer,  # The actual FMT model instance
        r_s_latent_dev: torch.Tensor,        # Shape: (B, DimW), on target device
        wa_latent_dev: torch.Tensor,         # Shape: (B, TotalAudioFrames, DimW), on target device
        we_latent_dev: torch.Tensor,         # Shape: (B, 1, NumEmotionClasses), on target device
        audio_num_frames: int,               # Total number of frames for the output sequence T

        # Parameters derived from the FMT model's configuration (or agent.G)
        model_num_prev_frames: int,
        model_num_frames_for_clip: int,
        model_dim_w: int,                # Dimension of motion latents (opt.dim_w)

        # ODE solver parameters
        ode_nfe: int,
        ode_method: str,
        ode_atol: float,
        ode_rtol: float,
        target_device: torch.device,     # Device for computations (opt.rank)

        # Classifier-Free Guidance scales
        a_cfg_scale: float,
        r_cfg_scale: float,
        e_cfg_scale: float,
        include_r_cfg: bool,

        # Noise generation parameters
        # Pre-configured torch.Generator or None
        noise_seed_generator: torch.Generator) -> torch.Tensor:
    """
    Performs the core ODE-based sampling loop for generating r_d latents.
    Returns r_d_latents on the target_device.
    """

    batch_size = wa_latent_dev.shape[0]
    is_we_dynamic = we_latent_dev.shape[1] > 1
    model_dim_e = we_latent_dev.shape[2]

    current_odeint_kwargs = {
        'atol': ode_atol,
        'rtol': ode_rtol,
        'method': ode_method
    }
    time_linspace = torch.linspace(0, 1, ode_nfe, device=target_device)

    sampled_chunks_list = []
    # Initialize prev_x_batch and prev_wa_batch for the first chunk
    prev_x_batch = torch.zeros(batch_size, model_num_prev_frames, model_dim_w, device=target_device)
    prev_wa_batch = torch.zeros(batch_size, model_num_prev_frames, model_dim_w, device=target_device)
    prev_we_batch = torch.zeros(batch_size, model_num_prev_frames, model_dim_e, device=target_device)

    total_num_chunks = math.ceil(audio_num_frames / model_num_frames_for_clip)
    logger.debug(f"Sampling using {total_num_chunks} chunks")
    # The ProgressBar should ideally be managed by the calling node,
    # but for direct reuse, we can pass a total and update function or instantiate here.
    # For now, let's use comfy.utils.ProgressBar directly as in the original.
    comfy_pbar = comfy.utils.ProgressBar(total_num_chunks)
    # logger.info(f"ODE sampling loop: {batch_size} item(s), {total_num_chunks} chunks.") # Logging can be done by caller

    # fmt_model is assumed to be already on target_device by the caller

    for chunk_idx in range(total_num_chunks):
        x0_chunk_batch = torch.randn(batch_size, model_num_frames_for_clip, model_dim_w,
                                     device=target_device, generator=noise_seed_generator)

        start_idx = chunk_idx * model_num_frames_for_clip
        end_idx = (chunk_idx + 1) * model_num_frames_for_clip
        wa_chunk_batch = wa_latent_dev[:, start_idx:end_idx, :]

        current_chunk_len = wa_chunk_batch.shape[1]
        if current_chunk_len < model_num_frames_for_clip:
            padding_size = model_num_frames_for_clip - current_chunk_len
            wa_chunk_batch = F.pad(wa_chunk_batch, (0, 0, 0, padding_size), mode='replicate')

        # --- Slice we_chunk_batch if dynamic ---
        if is_we_dynamic:
            we_chunk_batch = we_latent_dev[:, start_idx:end_idx, :]
            # Pad if necessary
            if we_chunk_batch.shape[1] < model_num_frames_for_clip:
                padding_size = model_num_frames_for_clip - we_chunk_batch.shape[1]
                we_chunk_batch = F.pad(we_chunk_batch, (0, 0, 0, padding_size), mode='replicate')
        else:
            # If static, just pass the original (B, 1, E) tensor
            we_chunk_batch = we_latent_dev

        def fmt_ode_func_batch(t_scalar, current_x_batch):
            # Ensure t_scalar is correctly shaped for fmt.forward_with_cfv
            # (which expects a scalar or a (B,) tensor for its 't' arg, then unsqueezes)
            t_for_fmt = t_scalar
            if t_scalar.ndim == 0:  # If scalar
                t_for_fmt = t_scalar.unsqueeze(0)
            elif t_scalar.ndim == 1 and t_scalar.shape[0] == 1:  # If (1,)
                pass  # Already fine
            else:
                # This case should generally not be hit by torchdiffeq.odeint with fixed steps
                raise ValueError(f"Unexpected time tensor shape from odeint: {t_scalar.shape}")

            output_combined_batch = fmt_model.forward_with_cfv(
                t=t_for_fmt,
                x=current_x_batch,
                wa=wa_chunk_batch,
                wr=r_s_latent_dev,
                we=we_chunk_batch,
                prev_x=prev_x_batch,
                prev_wa=prev_wa_batch,
                prev_we=prev_we_batch,
                a_cfg_scale=a_cfg_scale,
                r_cfg_scale=r_cfg_scale,
                e_cfg_scale=e_cfg_scale,
                include_r_cfg=include_r_cfg
            )
            # fmt.forward_with_cfv returns combined (prev+current), so slice:
            return output_combined_batch[:, model_num_prev_frames:, :]

        trajectory_batch = odeint(fmt_ode_func_batch, x0_chunk_batch, time_linspace, **current_odeint_kwargs)
        current_sample_output_batch = trajectory_batch[-1]
        sampled_chunks_list.append(current_sample_output_batch)

        # Update prev_x_batch and prev_wa_batch for the next iteration
        if current_sample_output_batch.shape[1] >= model_num_prev_frames:
            prev_x_batch = current_sample_output_batch[:, -model_num_prev_frames:, :]
        else:  # Should not happen if model_num_prev_frames <= model_num_frames_for_clip
            prev_x_batch = F.pad(current_sample_output_batch, (0, 0, 0, model_num_prev_frames -
                                 current_sample_output_batch.shape[1]),
                                 mode='replicate')[:, -model_num_prev_frames:, :]

        if wa_chunk_batch.shape[1] >= model_num_prev_frames:
            prev_wa_batch = wa_chunk_batch[:, -model_num_prev_frames:, :]
        else:  # Should not happen
            prev_wa_batch = F.pad(wa_chunk_batch, (0, 0, 0, model_num_prev_frames - wa_chunk_batch.shape[1]),
                                  mode='replicate')[:, -model_num_prev_frames:, :]

        # Update prev_we_batch
        # For both static and dynamic `we`, we must provide a `prev_we`.
        # If static, the `prev_we` will just be the static `we` repeated.
        # If dynamic, it's the slice from the end of the current chunk.
        # The logic inside FMT.forward handles the repetition if we give it a static `we_chunk_batch`.
        # However, it's cleaner to handle it here.
        if is_we_dynamic:
            prev_we_batch = we_chunk_batch[:, -model_num_prev_frames:]
        else:  # we is static (B, 1, E)
            # Create a prev_we that is also the static emotion
            prev_we_batch = we_chunk_batch.repeat(1, model_num_prev_frames, 1)

        comfy_pbar.update(1)  # Update progress bar

    r_d_latents_full_gpu = torch.cat(sampled_chunks_list, dim=1)
    # Trim to the exact audio_num_frames length
    r_d_latents_gpu = r_d_latents_full_gpu[:, :audio_num_frames, :]

    return r_d_latents_gpu  # Return on target_device, caller handles .cpu()


class FloatSampleMotionSequenceRD:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "r_s_latent": ("TORCH_TENSOR",),
                "wa_latent": ("TORCH_TENSOR",),
                "audio_num_frames": ("INT", {"forceInput": True}),
                "we_latent": ("TORCH_TENSOR",),
                "float_pipe": ("FLOAT_PIPE",),
                "a_cfg_scale": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "e_cfg_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "seed": ("INT", {"default": 62064758300528, "min": 0, "max": 2**53 - 1, "control_after_generate": False}),
                "discard": ("STRING", {"default": "None", "tooltip": "Workaround for ComfyUI frontend bug"}),
            }
        }

    RETURN_TYPES = ("TORCH_TENSOR", "FLOAT_PIPE")
    RETURN_NAMES = ("r_d_latents", "float_pipe")
    FUNCTION = "sample_rd_sequence"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Samples RD using FMT and ODE, with some ODE params from pipe's options."
    UNIQUE_NAME = "FloatSampleMotionSequenceRD"
    DISPLAY_NAME = "FLOAT Sample Motion Sequence rd"

    def sample_rd_sequence(self, r_s_latent: torch.Tensor, wa_latent: torch.Tensor,
                           audio_num_frames: int, we_latent: torch.Tensor, float_pipe: InferenceAgent,
                           a_cfg_scale: float, e_cfg_scale: float, seed: int, discard: str):
        agent = float_pipe
        opt = agent.opt

        # --- Input Validation ---
        if not all(isinstance(t, torch.Tensor) for t in [r_s_latent, wa_latent, we_latent]):
            raise TypeError("All latent inputs (r_s, wa, we) must be torch.Tensors.")

        batch_size = wa_latent.shape[0]
        if not (r_s_latent.shape[0] == batch_size and we_latent.shape[0] == batch_size):
            raise ValueError(f"Batch size mismatch: wa_latent has {batch_size}, "
                             f"r_s_latent has {r_s_latent.shape[0]}, "
                             f"we_latent has {we_latent.shape[0]}. All must match.")

        if wa_latent.shape[1] != audio_num_frames:
            logger.warning(f"wa_latent time dimension ({wa_latent.shape[1]}) "
                           f"differs from audio_num_frames ({audio_num_frames}). "
                           f"Using wa_latent.shape[1] for chunking if shorter, "
                           f"or audio_num_frames for trimming if wa_latent is longer.")
            # The loop below uses audio_num_frames for total chunks,
            # and slices/pads wa_latent_dev based on chunk_idx.
            # Final trimming is to audio_num_frames. This should be robust.

        # --- Prepare parameters for the helper function ---
        fmt_model_to_use = agent.G.fmt

        # Get parameters from agent.G (model's fixed config) and agent.opt (runtime/ODE settings)
        model_num_prev_frames = agent.G.num_prev_frames
        model_num_frames_for_clip = agent.G.num_frames_for_clip
        model_dim_w = opt.dim_w  # Dimension of the motion latents

        ode_nfe = opt.nfe
        ode_method = opt.torchdiffeq_ode_method
        ode_atol = opt.ode_atol
        ode_rtol = opt.ode_rtol
        target_device_for_sampling = opt.rank

        r_cfg_scale_from_opt = opt.r_cfg_scale

        # Handle noise generator
        noise_gen = None
        if opt.fix_noise_seed:
            noise_gen = torch.Generator(opt.rank)
            # Your original code used seed == -1 to indicate using opt.seed
            # If seed is -1 from UI, use opt.seed, otherwise use the provided seed.
            final_seed_value = opt.seed if seed == -1 else seed
            noise_gen.manual_seed(final_seed_value)
            logger.debug(f"Using fixed seed: {final_seed_value} for ODE sampling.")
        else:
            # If not fixing noise via opt.fix_noise_seed, but a seed is provided, use it.
            # If g is None for torch.randn, it uses global RNG.
            # To make `seed` input always effective if fix_noise_seed is False,
            # we can still create a generator. Or pass None to use global.
            # For consistency, let's always use a generator if a seed is given,
            # or None if we want truly random.
            # Your original code sets g=None if opt.fix_noise_seed is False.
            # Let's stick to that behavior for noise_seed_generator.
            if seed != -1:  # If a specific seed is given, and not the "use opt.seed" signal
                noise_gen = torch.Generator(opt.rank)
                noise_gen.manual_seed(seed)
                logger.debug(f"Using provided seed: {seed} for ODE sampling (fix_noise_seed is False).")
            else:
                logger.debug("Not using a fixed seed (opt.fix_noise_seed is False and seed is -1). "
                             "Global RNG will be used by randn if generator is None.")
                # torch.randn with generator=None uses global RNG.

        # Ensure input latents are on the correct device
        r_s_latent_dev = r_s_latent.to(target_device_for_sampling)
        wa_latent_dev = wa_latent.to(target_device_for_sampling)
        we_latent_dev = we_latent.to(target_device_for_sampling)

        logger.info(f"Calling ODE sampling loop for {batch_size} item(s).")
        fmt_model_to_use.cudnn_benchmark_setting = opt.cudnn_benchmark_enabled  # Pass this for the helper's context manager
        fmt_model_to_use.target_device = target_device_for_sampling
        with model_to_target(logger, fmt_model_to_use):
            r_d_latents_gpu = _perform_ode_sampling_loop(
                fmt_model=fmt_model_to_use,
                r_s_latent_dev=r_s_latent_dev,
                wa_latent_dev=wa_latent_dev,
                we_latent_dev=we_latent_dev,
                audio_num_frames=audio_num_frames,
                model_num_prev_frames=model_num_prev_frames,
                model_num_frames_for_clip=model_num_frames_for_clip,
                model_dim_w=model_dim_w,
                ode_nfe=ode_nfe,
                ode_method=ode_method,
                ode_atol=ode_atol,
                ode_rtol=ode_rtol,
                target_device=target_device_for_sampling,
                a_cfg_scale=a_cfg_scale,
                r_cfg_scale=r_cfg_scale_from_opt,  # Using value from opt
                e_cfg_scale=e_cfg_scale,
                include_r_cfg=False,
                noise_seed_generator=noise_gen,
            )
            r_d_latents_cpu = r_d_latents_gpu.cpu()

            return (r_d_latents_cpu, float_pipe)


class FloatDecodeLatentsToImages:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "appearance_pipe": ("FLOAT_APPEARANCE_PIPE", {
                    "tooltip": "The bundled appearance information (s_r latent and feature maps) from the "
                    "FloatEncodeImageToLatents node. (Ws→r)"}),
                "r_d_latents": ("TORCH_TENSOR",),         # (B, NumFrames, DimW)
                "float_pipe": ("FLOAT_PIPE",),
            }
        }

    RETURN_TYPES = ("IMAGE",  # ComfyUI Standard: (B*T, H, W, C) on CPU
                    "FLOAT", "FLOAT_PIPE")
    RETURN_NAMES = ("images", "fps", "float_pipe")
    FUNCTION = "decode_latents_to_images"
    CATEGORY = BASE_CATEGORY
    DESCRIPTION = "Decodes FLOAT latents (SR, SR_feats, RD) into an image sequence."
    UNIQUE_NAME = "FloatDecodeLatentsToImages"
    DISPLAY_NAME = "FLOAT Decode Latents to Images"

    def decode_latents_to_images(self, appearance_pipe: Dict,
                                 r_d_latents: torch.Tensor,
                                 float_pipe: InferenceAgent):
        agent = float_pipe
        opt = agent.opt

        # Unpack the appearance_pipe dictionary
        try:
            s_r_latent = appearance_pipe["h_source"]
            s_r_feats_list = appearance_pipe["feats"]
        except KeyError as e:
            raise KeyError(f"Input 'appearance_pipe' is missing an expected key: {e}. "
                           "It must be the output of a FloatEncodeImageToLatents node.")

        # --- Input Validation ---
        if not all(isinstance(t, torch.Tensor) for t in [s_r_latent, r_d_latents]):
            raise TypeError("Inputs s_r_latent and r_d_latents must be torch.Tensors.")
        if not (isinstance(s_r_feats_list, list) and all(isinstance(t, torch.Tensor) for t in s_r_feats_list)):
            raise TypeError("appearance_pipe['feats'] must be a list of Tensors.")

        batch_size = s_r_latent.shape[0]
        if not (r_d_latents.shape[0] == batch_size and
                all(feat.shape[0] == batch_size for feat in s_r_feats_list)):
            s_r_feats_batch_sizes = [feat.shape[0] for feat in s_r_feats_list]
            raise ValueError(
                f"Batch size mismatch: s_r_latent {batch_size}, r_d_latents {r_d_latents.shape[0]}, "
                f"s_r_feats batch sizes {s_r_feats_batch_sizes}. All must match."
            )

        num_frames_per_sequence = r_d_latents.shape[1]  # T dimension
        if num_frames_per_sequence == 0:
            logger.warning("r_d_latents has 0 frames. Returning empty image batch.")
            dummy_h, dummy_w, dummy_c = opt.input_size, opt.input_size, opt.input_nc
            # Shape for IMAGE is (N, H, W, C). If T=0, then N = B*0 = 0.
            empty_images = torch.empty((0, dummy_h, dummy_w, dummy_c), dtype=torch.float32, device='cpu')
            return (empty_images, opt.fps, float_pipe)

        original_agent_pbar_ref = None
        # Total frames to show progress for is B * T
        comfy_pbar_decode = comfy.utils.ProgressBar(num_frames_per_sequence * batch_size)

        if hasattr(agent.G, 'pbar'):
            original_agent_pbar_ref = agent.G.pbar
        agent.G.pbar = comfy_pbar_decode

        agent.G.motion_autoencoder.dec.target_device = opt.rank
        agent.G.motion_autoencoder.dec.cudnn_benchmark_setting = opt.cudnn_benchmark_enabled
        with model_to_target(logger, agent.G.motion_autoencoder.dec):
            try:
                s_r_dev = s_r_latent.to(opt.rank)
                s_r_feats_dev_list = [feat.to(opt.rank) for feat in s_r_feats_list]
                r_d_dev = r_d_latents.to(opt.rank)

                decoded_image_sequences_list = []  # To collect (T, H, W, C) tensors

                if batch_size > 1:
                    logger.info(f"Decoding batch of {batch_size} items, each with {num_frames_per_sequence} frames.")

                for b_idx in range(batch_size):
                    s_r_item = s_r_dev[b_idx].unsqueeze(0)
                    s_r_feats_item = [feat[b_idx].unsqueeze(0) for feat in s_r_feats_dev_list]
                    r_d_item = r_d_dev[b_idx].unsqueeze(0)

                    # agent.G.decode_latent_into_processed_images is assumed to take B=1 input
                    # and return (T, H, W, C) for that single batch item.
                    # Its internal progress bar will be updated T times for this item.
                    images_thwc_cpu_item = agent.G.decode_latent_into_processed_images(
                        s_r=s_r_item,
                        s_r_feats=s_r_feats_item,
                        r_d=r_d_item)  # Output: (T, H, W, C)
                    decoded_image_sequences_list.append(images_thwc_cpu_item)

                # Concatenate along dim=0 to get (B*T, H, W, C)
                if not decoded_image_sequences_list:  # Should not happen if batch_size > 0
                    final_images_output_cpu = torch.empty((0, opt.input_size, opt.input_size, opt.input_nc),
                                                          dtype=torch.float32, device='cpu')
                else:
                    final_images_output_cpu = torch.cat(decoded_image_sequences_list, dim=0)

                return (final_images_output_cpu, opt.fps, float_pipe)

            finally:
                if hasattr(agent.G, 'pbar') and original_agent_pbar_ref is not None:
                    agent.G.pbar = original_agent_pbar_ref
                elif hasattr(agent.G, 'pbar') and comfy_pbar_decode is agent.G.pbar:
                    agent.G.pbar = None
