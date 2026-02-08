# Import necessary libraries
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

# Load datasets
train_path = 'train.csv'
test_path = 'test.csv'

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# Load ClassesMap
class_map = {
    "Politics": 0,
    "Sports": 1,
    "Media": 2,
    "Market & Economy": 3,
    "STEM": 4
}

# Text preprocessing function
def preprocess_text(text):
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    return text

# Fill missing values in the 'Discussion' column with empty strings
train_df['Discussion'] = train_df['Discussion'].fillna("")
test_df['Discussion'] = test_df['Discussion'].fillna("")

train_df['cleaned_discussion'] = train_df['Discussion'].apply(preprocess_text)
test_df['cleaned_discussion'] = test_df['Discussion'].apply(preprocess_text)

# Map category names to numerical labels based on ClassesMap
train_df['encoded_category'] = train_df['Category'].map(class_map)

tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(train_df['cleaned_discussion'])

train_sequences = tokenizer.texts_to_sequences(train_df['cleaned_discussion'])
test_sequences = tokenizer.texts_to_sequences(test_df['cleaned_discussion'])

# Pad sequences to a uniform length
max_length = 100
train_padded = pad_sequences(train_sequences, maxlen=max_length, padding='post', truncating='post')
test_padded = pad_sequences(test_sequences, maxlen=max_length, padding='post', truncating='post')

X_train, X_val, y_train, y_val = train_test_split(
    train_padded, train_df['encoded_category'], test_size=0.2, random_state=42)

input_layer = Input(shape=(max_length,), name='Input')
embedding_layer = Embedding(input_dim=10000, output_dim=128, input_length=max_length, name='Embedding')(input_layer)

conv_layer_1 = Conv1D(filters=128, kernel_size=5, activation='relu', name='Conv1D_1')(embedding_layer)
maxpool_layer_1 = MaxPooling1D(pool_size=2, name='MaxPooling_1')(conv_layer_1)

conv_layer_2 = Conv1D(filters=64, kernel_size=3, activation='relu', name='Conv1D_2')(maxpool_layer_1)
maxpool_layer_2 = MaxPooling1D(pool_size=2, name='MaxPooling_2')(conv_layer_2)

conv_layer_3 = Conv1D(filters=32, kernel_size=3, activation='relu', name='Conv1D_3')(maxpool_layer_2)
maxpool_layer_3 = MaxPooling1D(pool_size=2, name='MaxPooling_3')(conv_layer_3)

flatten_layer = Flatten(name='Flatten')(maxpool_layer_3)

dense_layer_1 = Dense(256, activation='relu', name='Dense_1')(flatten_layer)
dropout_layer_1 = Dropout(0.5, name='Dropout_1')(dense_layer_1)

dense_layer_2 = Dense(128, activation='relu', name='Dense_2')(dropout_layer_1)
dropout_layer_2 = Dropout(0.5, name='Dropout_2')(dense_layer_2)

output_layer = Dense(len(class_map), activation='softmax', name='Output')(dropout_layer_2)

model_improved = Model(inputs=input_layer, outputs=output_layer, name='Improved_CNN_Model_From_Scratch')

model_improved.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model_improved.summary()

# Train the  CNN model
history_improved = model_improved.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    verbose=2
)

final_train_accuracy_improved = history_improved.history['accuracy'][-1]
final_val_accuracy_improved = history_improved.history['val_accuracy'][-1]

print(f"Final Training Accuracy: {final_train_accuracy_improved:.4f}")
print(f"Final Validation Accuracy: {final_val_accuracy_improved:.4f}")

train_accuracy = history_improved.history['accuracy']
val_accuracy = history_improved.history['val_accuracy']

plt.figure(figsize=(10, 6))
plt.plot(train_accuracy, label='Training Accuracy', color='blue')
plt.plot(val_accuracy, label='Validation Accuracy', color='orange')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Generate predictions for the entire test dataset
test_predictions_improved = model_improved.predict(test_padded)
test_predicted_labels_improved = np.argmax(test_predictions_improved, axis=1)  # Use numerical labels directly

submission_df_improved = pd.DataFrame({
    'SampleID': test_df['SampleID'],
    'Category': test_predicted_labels_improved
})

# Save the predictions to sample_submission.csv
submission_df_improved.to_csv('sample_submission.csv', index=False)

print("Submission file saved as 'sample_submission.csv'")
