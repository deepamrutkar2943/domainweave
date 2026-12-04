
# import os
# from pathlib import Path
# from modelscope import snapshot_download


# # Where downloaded models will be stored
# DOWNLOAD_DIR = Path("F:\OS MODELS")


# def download_model(model_id):
#     """
#     Download any model repository from ModelScope.
#     Example: Qwen/Qwen3-0.6B
#     """

#     model_name = model_id.split("/")[-1]
#     save_path = DOWNLOAD_DIR / model_name

#     DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

#     print("\n====================================")
#     print(f"Model ID : {model_id}")
#     print(f"Save To  : {save_path}")
#     print("====================================\n")

#     try:
#         model_path = snapshot_download(
#             model_id=model_id,
#             local_dir=str(save_path),
#             max_workers=2
#         )

#         print("\nDownload completed successfully!")
#         print(f"Model location: {model_path}")

#     except Exception as e:
#         print("\nDownload failed!")
#         print(f"Error: {e}")


# if __name__ == "__main__":

#     print("MODEL SCOPE DOWNLOADER")
#     print("----------------------")

#     while True:
#         model_id = input(
#             "\nEnter ModelScope model ID (or 'exit'): "
#         ).strip()

#         if model_id.lower() == "exit":
#             print("Exiting downloader.")
#             break

#         if "/" not in model_id:
#             print("Invalid model ID. Expected format: owner/model")
#             continue

#         download_model(model_id)

from llama_cpp import Llama

MODEL_PATH = r"F:\OS MODELS\Qwen2.5-Coder-3B-Instruct-GGUF\qwen2.5-coder-3b-instruct-q4_k_m.gguf"

print("Loading Qwen model...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=4,
    verbose=False
)

print("\nModel loaded successfully!")
print("Type 'exit' to quit.\n")

while True:
    prompt = input("You: ")

    if prompt.lower() == "exit":
        break

    response = llm.create_chat_completion(
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=300,
        temperature=0.7
    )

    print("\nQwen:", response["choices"][0]["message"]["content"])
    print()
