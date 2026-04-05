# ASL Model Training TODO

**Approved Plan:** Update process_dataset.py to process both digits and alphabet datasets, regenerate landmarks_data.csv, retrain model.

## Steps:
- [x] 1. Create TODO.md with plan steps
- [x] 2. Edit process_dataset.py to update DATA_DIRS to both datasets
- [ ] 2.5. Fix dependencies by reinstalling TensorFlow/Mediapipe/protobuf
- [ ] 3. Run python process_dataset.py to generate new combined landmarks_data.csv
- [ ] 4. Run python train_model.py to train and save new model
- [ ] 5. Verify model files (asl_model.keras, classes.npy, scaler.pkl)
- [ ] 6. Mark complete and cleanup TODO.md

