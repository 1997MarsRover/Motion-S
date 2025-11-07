#!/bin/bash

# Download the models/encoder_final.pth and decoder_final.pth from the Google Cloud Storage bucket
gsutil cp gs://tokenizer-motion-s/Models/encoder_final.pth models/encoder_final.pth
gsutil cp gs://tokenizer-motion-s/Models/decoder_final.pth models/decoder_final.pth
gsutil cp gs://tokenizer-motion-s/tokenizer_config.json models/tokenizer_config.json
gsutil cp gs://tokenizer-motion-s/batch_summary.npz data/batch_summary.npz


