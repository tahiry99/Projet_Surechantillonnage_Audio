import torch
import random

class SpecAugment:
    """
    Applique Frequency Masking et Time Masking sur un spectrogramme 2D [1, Freq, Time].
    """
    def __init__(self, freq_mask_param=15, time_mask_param=35, noise_factor=0.005):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.noise_factor = noise_factor

    def add_white_noise(self, spec):
        noise = torch.randn_like(spec) * self.noise_factor
        return spec + noise

    def frequency_mask(self, spec):
        # spec shape: [1, n_mels, time_steps]
        _, num_mels, _ = spec.shape
        f = random.randint(0, self.freq_mask_param)
        f0 = random.randint(0, max(0, num_mels - f))
        spec[:, f0:f0 + f, :] = 0.0
        return spec

    def time_mask(self, spec):
        _, _, time_steps = spec.shape
        t = random.randint(0, self.time_mask_param)
        t0 = random.randint(0, max(0, time_steps - t))
        spec[:, :, t0:t0 + t] = 0.0
        return spec

    def __call__(self, spec):
        # On applique le bruit blanc
        spec = self.add_white_noise(spec)
        # On applique dynamiquement les masques
        if random.random() > 0.5:
            spec = self.frequency_mask(spec)
        if random.random() > 0.5:
            spec = self.time_mask(spec)
        return spec