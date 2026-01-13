from huggingface_hub import HfApi, create_repo, upload_folder

repo_id = "Signvrse/Motion-S-RVQ-VAE-Tokenizer"

# 1. Create the repo if it doesn't exist (it will skip if it does)
try:
    create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print(f"Repository {repo_id} is ready.")
except Exception as e:
    print(f"Error creating repo: {e}")

# 2. Upload the folder
upload_folder(
    folder_path="models",
    repo_id=repo_id,
    repo_type="model"
)