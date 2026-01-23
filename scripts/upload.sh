#!/bin/bash

# Upload the models/encoder_final.pth and decoder_final.pth to the Google Cloud Storage bucket
gsutil cp models/encoder_final.pth gs://tokenizer-motion-s/Models/encoder_final.pth
gsutil cp models/decoder_final.pth gs://tokenizer-motion-s/Models/decoder_final.pth

gsutil cp models/tokenizer_config.json gs://tokenizer-motion-s/tokenizer_config.json

gsutil cp data/batch_summary.npz gs://tokenizer-motion-s/batch_summary.npz