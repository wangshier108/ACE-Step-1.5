"""Success payload builders for ``generate_music`` orchestration."""

from typing import Any, Dict

from acestep.gpu_config import get_global_gpu_config
from loguru import logger


class GenerateMusicPayloadMixin:
    """Build audio/metadata payload structures returned by ``generate_music``."""

    def _build_generate_music_success_payload(
        self,
        outputs: Dict[str, Any],
        pred_wavs,
        pred_latents_cpu,
        time_costs: Dict[str, Any],
        seed_value_for_ui: int,
        actual_batch_size: int,
        progress: Any,
    ) -> Dict[str, Any]:
        """Assemble final success response from decoded tensors and model outputs.

        Args:
            outputs: Service output payload containing intermediate generation tensors.
            pred_wavs: Decoded waveform tensor shaped ``[batch, channels, samples]``.
            pred_latents_cpu: CPU latent tensor preserved for extra outputs.
            time_costs: Updated time-cost payload including decode/offload timings.
            seed_value_for_ui: Seed value displayed in UI outputs.
            actual_batch_size: Effective generation batch size.
            progress: Optional progress callback.

        Returns:
            Dict[str, Any]: Standard success payload returned by ``generate_music``.
        """
        logger.info("[generate_music] VAE decode completed. Preparing audio tensors...")
        if progress:
            progress(0.99, desc="Preparing audio data...")

        audio_tensors = []
        for index in range(actual_batch_size):
            # [PROFILING] Skip DtoH copy — keep tensor on device
            # audio_tensor = pred_wavs[index].cpu()
            audio_tensor = pred_wavs[index]
            audio_tensors.append(audio_tensor)
        # # Free the GPU waveform tensor now that all per-sample CPU copies are done.
        # del pred_wavs

        status_message = "Generation completed successfully!"
        logger.info(f"[generate_music] Done! Generated {len(audio_tensors)} audio tensors.")

        # In save-memory mode, skip storing intermediate tensors to reduce RAM
        # usage (~4-8 GB per generation). Only non-tensor metadata is kept.
        save_memory = get_global_gpu_config().save_memory_mode

        if save_memory:
            extra_outputs = {
                "spans": outputs.get("spans", []),
                "time_costs": time_costs,
                "seed_value": seed_value_for_ui,
            }
        else:
            # [PROFILING] Skip all intermediate tensor DtoH copies — not needed for inference
            # src_latents = outputs.get("src_latents")
            # target_latents_input = outputs.get("target_latents_input")
            # chunk_masks = outputs.get("chunk_masks")
            spans = outputs.get("spans", [])
            # latent_masks = outputs.get("latent_masks")
            #
            # encoder_hidden_states = outputs.get("encoder_hidden_states")
            # encoder_attention_mask = outputs.get("encoder_attention_mask")
            # context_latents = outputs.get("context_latents")
            # lyric_token_idss = outputs.get("lyric_token_idss")

            extra_outputs = {
                "pred_latents": None,  # was pred_latents_cpu
                "target_latents": None,  # was .detach().cpu()
                "src_latents": None,
                "chunk_masks": None,
                "latent_masks": None,
                "spans": spans,
                "time_costs": time_costs,
                "seed_value": seed_value_for_ui,
                "encoder_hidden_states": None,
                "encoder_attention_mask": None,
                "context_latents": None,
                "lyric_token_idss": None,
            }

        audios = []
        for audio_tensor in audio_tensors:
            audios.append({"tensor": audio_tensor, "sample_rate": self.sample_rate})

        return {
            "audios": audios,
            "status_message": status_message,
            "extra_outputs": extra_outputs,
            "success": True,
            "error": None,
        }
