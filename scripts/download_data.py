"""Download the radon survey into data/raw/ and check its checksum."""
from bayes_mcmc.data import RADON_FILE, download_radon

if __name__ == "__main__":
    download_radon()
    print(f"ok: {RADON_FILE}")
