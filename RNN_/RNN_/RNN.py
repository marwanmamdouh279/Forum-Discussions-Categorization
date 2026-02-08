# Import necessary libraries
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, Dense, Dropout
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
        text  = str(text) if text is not None else ""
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

train_df['encoded_category'] = train_df['Category'].map(class_map)

tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(train_df['cleaned_discussion'])

train_sequences = tokenizer.texts_to_sequences(train_df['cleaned_discussion'])
test_sequences = tokenizer.texts_to_sequences(test_df['cleaned_discussion'])

max_length = 100
train_padded = pad_sequences(train_sequences, maxlen=max_length, padding='post', truncating='post')
test_padded = pad_sequences(test_sequences, maxlen=max_length, padding='post', truncating='post')

X_train, X_val, y_train, y_val = train_test_split(
    train_padded, train_df['encoded_category'], test_size=0.2, random_state=42)

input_layer = Input(shape=(max_length,), name='Input')
embedding_layer = Embedding(input_dim=10000, output_dim=128, input_length=max_length, name='Embedding')(input_layer)

rnn_layer_1 = SimpleRNN(256, activation='tanh', return_sequences=True, name='SimpleRNN_1')(embedding_layer)
rnn_layer_2 = SimpleRNN(128, activation='tanh', return_sequences=False, name='SimpleRNN_2')(rnn_layer_1)

dense_layer_1 = Dense(256, activation='relu', name='Dense_1')(rnn_layer_2)
dropout_layer_1 = Dropout(0.5, name='Dropout_1')(dense_layer_1)
dense_layer_2 = Dense(128, activation='relu', name='Dense_2')(dropout_layer_1)
dropout_layer_2 = Dropout(0.5, name='Dropout_2')(dense_layer_2)

output_layer = Dense(len(class_map), activation='softmax', name='Output')(dropout_layer_2)

model_rnn_improved = Model(inputs=input_layer, outputs=output_layer, name='Improved_RNN_Model')
model_rnn_improved.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model_rnn_improved.summary()

history_rnn_improved = model_rnn_improved.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    verbose=2
)

test_predictions_rnn = model_rnn_improved.predict(test_padded)
test_predicted_labels_rnn = np.argmax(test_predictions_rnn, axis=1)

# Prepare the submission file
submission_df_rnn = pd.DataFrame({
    'SampleID': test_df['SampleID'],  # Match the test dataset's SampleID
    'Category': test_predicted_labels_rnn  # Save numerical labels for all samples
})

# Save the predictions to a CSV file
submission_df_rnn.to_csv('sample_submission_rnn_scratch.csv', index=False)
print("Submission file saved as 'sample_submission_rnn_scratch.csv'")

# Summarize and plot accuracy
train_accuracy_improved = history_rnn_improved.history['accuracy']
val_accuracy_improved = history_rnn_improved.history['val_accuracy']

# Print final training and validation accuracy
print(f"Final Training Accuracy: {train_accuracy_improved[-1]:.4f}")
print(f"Final Validation Accuracy: {val_accuracy_improved[-1]:.4f}")

# Plot accuracy over epochs
plt.figure(figsize=(10, 6))
plt.plot(train_accuracy_improved, label='Training Accuracy')
plt.plot(val_accuracy_improved, label='Validation Accuracy')
plt.title('Improved Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.show()
