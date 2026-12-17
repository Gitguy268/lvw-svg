set -eu
fetch_model() {
  mkdir -p "$1"
  for f in $(curl -fsSL "https://huggingface.co/api/models/$2/revision/$3" | jq -r '.siblings[].rfilename' | grep -E '^(.*\.json|merges.txt|chat_template.jinja|model.*safetensors|pytorch_model.bin)$'); do
    if [ ! -s "$1/$f" ]; then
      curl -fLsS --retry 3 "https://huggingface.co/$2/resolve/$3/$f" -o "$1/$f.part"
      mv "$1/$f.part" "$1/$f"
    fi
  done
}
fetch_model qwen mlx-community/Qwen3.5-2B-4bit 674aaa7240b91e8012fcad5d791b7dfe5ba90207
fetch_model clip openai/clip-vit-base-patch32 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268
fetch_model qwen-bf16 Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc
