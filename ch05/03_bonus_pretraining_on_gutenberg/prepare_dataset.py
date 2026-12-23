# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Modified to remove the gutenberg dependency.

import argparse
import os
import re
from tqdm import tqdm


def strip_headers(text):
    """删除 Project Gutenberg 电子书的头部和尾部声明"""
    start_pattern = (
        r"\*\*\*\s*START OF (?:THE\s+|THIS\s+)?"
        r"PROJECT GUTENBERG EBOOK.*?\*\*\*"
    )
    end_pattern = (
        r"\*\*\*\s*END OF (?:THE\s+|THIS\s+)?"
        r"PROJECT GUTENBERG EBOOK.*?\*\*\*"
    )

    # 删除头部：保留 START 标记之后的正文
    start_match = re.search(start_pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if start_match:
        text = text[start_match.end():]

    # 删除尾部：保留 END 标记之前的正文
    end_match = re.search(end_pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if end_match:
        text = text[:end_match.start()]

    return text.strip()


def is_english(text, threshold=0.9):
    """根据 ASCII 字符比例粗略判断是否为英文文本"""
    if not text:
        return False
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    return ascii_chars / len(text) > threshold


def combine_files(
    file_paths,
    target_dir,
    max_size_mb=500,
    separator="<|endoftext|>",
    fallback_encoding="latin1"
):
    """清洗并合并文本文件，每个输出文件尽量不超过指定大小"""
    os.makedirs(target_dir, exist_ok=True)

    current_content = []
    current_size = 0
    file_counter = 1

    max_size_bytes = max_size_mb * 1024 * 1024
    separator_size = len(separator.encode("utf-8"))

    def save_file(contents, counter):
        target_file_path = os.path.join(
            target_dir, f"combined_{counter}.txt"
        )
        with open(target_file_path, "w", encoding="utf-8") as target_file:
            target_file.write(separator.join(contents))

    for file_path in tqdm(file_paths, desc="Processing files"):
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read()
        except UnicodeDecodeError:
            tqdm.write(f"Warning: Trying {fallback_encoding} for {file_path}")
            with open(file_path, "r", encoding=fallback_encoding) as file:
                content = file.read()

        # 跳过非英文或空文本
        if not is_english(content):
            tqdm.write(f"Skipping non-English or empty file: {file_path}")
            continue

        # 删除 Gutenberg 头尾声明
        content = strip_headers(content)

        # 统一换行符，合并多余空行
        content = content.replace("\r\n", "\n").replace("\r", "\n")
        content = re.sub(r"\n\s*\n", "\n\n", content).strip()

        if not content:
            continue

        estimated_size = len(content.encode("utf-8"))

        # 如果已有内容，需要计算分隔符大小
        additional_size = estimated_size
        if current_content:
            additional_size += separator_size

        # 超过限制时，先保存当前文件
        if current_content and current_size + additional_size > max_size_bytes:
            save_file(current_content, file_counter)
            file_counter += 1
            current_content = []
            current_size = 0
            additional_size = estimated_size

        # 单个文本超过限制时提示
        if estimated_size > max_size_bytes:
            tqdm.write(
                f"Warning: {file_path} exceeds {max_size_mb} MB."
            )

        current_content.append(content)
        current_size += additional_size

    # 保存最后一批内容
    if current_content:
        save_file(current_content, file_counter)
        return file_counter

    return file_counter - 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Preprocess and combine Gutenberg text files for LLM pretraining"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="gutenberg/data/raw",
        help="Directory containing the downloaded raw training data"
    )

    parser.add_argument(
        "--max_size_mb",
        type=int,
        default=500,
        help="Maximum size of each combined file in MB"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="gutenberg_preprocessed",
        help="Directory for preprocessed output files"
    )

    args = parser.parse_args()

    # 递归查找所有文本文件
    all_files = [
        os.path.join(path, name)
        for path, subdirs, files in os.walk(args.data_dir)
        for name in files
        if name.endswith((".txt", ".txt.utf8"))
    ]

    print(f"{len(all_files)} file(s) to process.")

    file_counter = combine_files(
        all_files,
        args.output_dir,
        max_size_mb=args.max_size_mb
    )

    print(
        f"{file_counter} file(s) saved in "
        f"{os.path.abspath(args.output_dir)}"
    )
