from __future__ import annotations

import os
import numpy as np


def load_images(value):
    if value is None:
        return None
    values = value if isinstance(value, (list, tuple)) else [value]
    images = []
    for item in values:
        if isinstance(item, (str, os.PathLike)):
            from PIL import Image

            with Image.open(item) as image:
                images.append(image.convert("RGB"))
        else:
            images.append(item)
    return images


def expand_image_tokens(tokenizer, text: str, grid_thw, config) -> list[int]:
    grid = np.asarray(grid_thw).reshape(-1, 3)
    merge = config.vision_config.spatial_merge_size
    placeholder = tokenizer.convert_ids_to_tokens(config.image_token_id)
    pieces = text.split(placeholder)
    if len(pieces) - 1 != len(grid):
        raise ValueError(
            f"文本中有 {len(pieces) - 1} 个图像占位符，但与 {len(grid)} 张图片不匹配"
        )
    token_ids: list[int] = []
    for i, piece in enumerate(pieces):
        token_ids.extend(tokenizer(piece, add_special_tokens=False)["input_ids"])
        if i < len(pieces) - 1:
            temporal, height, width = map(int, grid[i])
            count = temporal * height * width // (merge * merge)
            token_ids.extend([config.image_token_id] * count)
    return token_ids


def mrope_positions(token_ids, grid_thw, config) -> np.ndarray:
    grid = np.asarray(grid_thw).reshape(-1, 3)
    merge = config.vision_config.spatial_merge_size
    image_token = config.image_token_id
    if config.video_token_id in token_ids:
        raise NotImplementedError("当前版本支持图像输入，视频输入尚未开放")

    pieces = []
    cursor = 0
    next_position = 0
    for image_index, image_grid in enumerate(grid):
        try:
            image_start = token_ids.index(image_token, cursor)
        except ValueError as exc:
            raise ValueError("image_grid_thw 中存在没有对应占位符的图像") from exc
        count = image_start - cursor
        if count:
            positions = np.arange(next_position, next_position + count)
            pieces.append(np.broadcast_to(positions, (3, count)))
            next_position += count

        end = image_start
        while end < len(token_ids) and token_ids[end] == image_token:
            end += 1
        temporal, height, width = map(int, image_grid)
        llm_h, llm_w = height // merge, width // merge
        count = temporal * llm_h * llm_w
        if end - image_start != count:
            raise ValueError(f"图像占位符数量应为 {count}，实际为 {end - image_start}")
        t = np.repeat(np.arange(temporal), llm_h * llm_w)
        h = np.tile(np.repeat(np.arange(llm_h), llm_w), temporal)
        w = np.tile(np.arange(llm_w), temporal * llm_h)
        positions = np.stack((t, h, w)).astype(np.int64) + next_position
        pieces.append(positions)
        next_position = int(positions.max()) + 1
        cursor = end

    if image_token in token_ids[cursor:]:
        raise ValueError("图像 token 多于 image_grid_thw 中的图像")
    count = len(token_ids) - cursor
    if count:
        positions = np.arange(next_position, next_position + count)
        pieces.append(np.broadcast_to(positions, (3, count)))
    return np.concatenate(pieces, axis=1).astype(np.int64, copy=False)
