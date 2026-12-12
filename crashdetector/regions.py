"""Preserve local spatial and temporal evidence from the frozen video encoder."""
import hashlib

import torch
from torch.nn import functional as F

from .model import Windows, preprocess, save_atomic
from .storage import local


def projection_matrix(width):
    generator = torch.Generator().manual_seed(10217)
    matrix = torch.randn(width, min(192,width), generator=generator)
    return torch.linalg.qr(matrix).Q.contiguous()


class RegionWindows(Windows):
    def __init__(self, model, device, spec, encoder_hash, projection, cache):
        super().__init__(model,device,spec,encoder_hash,cache)
        projection = projection.detach().cpu().contiguous()
        key = hashlib.sha256(projection.numpy().tobytes()).hexdigest()[:16]
        self.regions_folder = local(".cache/region-windows-v1") / (self.folder.name+"-"+key)
        self.projection = projection.to(device)

    @torch.no_grad()
    def get_regions(self, row):
        key = f"{row.get('sha256','')}_{row.get('start',0)}_{row.get('stop')}.pt"
        cache = self.regions_folder/key if self.frozen and row.get("sha256") else None
        if cache is not None and cache.is_file():
            item = torch.load(cache,map_location="cpu",weights_only=True)
            return item["starts"], item["features"].to(self.device), item["regions"].to(self.device)
        prefix = self.folder/"prefix-2"/key
        encoder = self.model.encoder
        from_cache = cache is not None and prefix.is_file()
        if from_cache:
            item = torch.load(prefix,map_location="cpu",weights_only=True,mmap=True)
            source = zip(item["starts"],item["hidden"].split(1))
        else:
            clip = self.read_clip(row)
            source = clip.windows(self.spec["seconds"],self.spec["frames"],self.spec["stride"])
        grid = encoder.config.image_size // encoder.config.patch_size
        starts, features, regions = [], [], []
        for start,value in source:
            with torch.autocast(self.device.type,enabled=self.device.type=="cuda"):
                if from_cache:
                    hidden = value.to(self.device)
                    for layer in encoder.encoder.layer[-2:]:
                        hidden = layer(hidden)
                    if encoder.layernorm is not None:
                        hidden = encoder.layernorm(hidden)
                else:
                    pixels = preprocess(value,self.device,self.spec)
                    hidden = encoder(pixel_values=pixels).last_hidden_state
                features.append(self.model.norm(hidden.mean(1)).float())
                tokens = hidden.reshape(1,-1,grid,grid,hidden.shape[-1]).permute(0,4,1,2,3)
                cells = F.adaptive_avg_pool3d(tokens,(2,3,3)).permute(0,2,3,4,1).reshape(1,2,9,-1)
                regions.append((self.model.norm(cells) @ self.projection).half())
            starts.append(float(start))
        full, patches = torch.cat(features),torch.cat(regions)
        if cache is not None:
            save_atomic(cache,dict(starts=starts,features=full.cpu(),regions=patches.cpu()),immutable_cache=True)
        return starts,full,patches
