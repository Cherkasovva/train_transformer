import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

# Позиционное кодирование: добавить информацию о позиции слов в последовательности

class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, # максимальная длина последовательности
                 vocab_size, # размер словаря
                 embed_dim): # размерность эмбеддинга
        super().__init__()
        self.token_embeddings = layers.Embedding(vocab_size, embed_dim) # Создание слоя для эмбеддинга слов (токенов)
        self.position_embeddings = layers.Embedding(sequence_length, embed_dim) # Создание слоя для эмбеддинга позиций
        self.sequence_length = sequence_length

    def call(self, inputs): # Метод прямого прохода
        length = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=length, delta=1)
        # Создание тензора позиций
        embedded_tokens = self.token_embeddings(inputs)
        embedded_positions = self.position_embeddings(positions)
        # Преобразование индексов слов в векторные представления. Получение векторных представлений для каждой позиции
        return embedded_tokens + embedded_positions

# Декодерный блок

class TransformerDecoder(layers.Layer):
    def __init__(self, embed_dim, # размерность эмбеддинга
                 latent_dim, # размер скрытого слоя в FFN
                 num_heads):
        super().__init__()
        self.attention = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim) # Multi-Head Attention
        self.ffn = keras.Sequential([
            layers.Dense(latent_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        # Полносвязные слои
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()

    def call(self, inputs): 
        attn_output = self.attention(inputs, inputs) # Создание двух слоёв нормализации
        out1 = self.layernorm_1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        return self.layernorm_2(out1 + ffn_output)

# Подготовка данных

dataset = keras.utils.text_dataset_from_directory(
    directory="aclImdb",
    label_mode=None,
    batch_size=256
)

dataset = dataset.map(lambda x: tf.strings.regex_replace(x, "<br />", " "))

sequence_length = 100
vocab_size = 15000

# Векторизация текста
text_vectorization = layers.TextVectorization(
    max_tokens=vocab_size,
    output_mode="int",
    output_sequence_length=sequence_length
)

text_vectorization.adapt(dataset)

# Подготовка данных для языковой модели
def prepare_lm_dataset(text_batch):
    vec = text_vectorization(text_batch)
    return vec[:, :-1], vec[:, 1:]

lm_dataset = dataset.map(prepare_lm_dataset)

# Архитектура модели

embed_dim = 256
latent_dim = 2048
num_heads = 2

inputs = keras.Input(shape=(None,), dtype="int64")
x = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(inputs) # Применение позиционного эмбеддинга к входу
x = TransformerDecoder(embed_dim, latent_dim, num_heads)(x) # Применение одного декодерного блока
outputs = layers.Dense(vocab_size, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.compile(loss="sparse_categorical_crossentropy", optimizer="rmsprop")

# Генерация текста

tokens_index = dict(enumerate(text_vectorization.get_vocabulary()))
index_to_token = tokens_index

def sample_next(preds, temperature=1.0):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    preds = np.exp(preds) / np.sum(np.exp(preds))
    return np.random.choice(len(preds), p=preds)

class TextGenerator(keras.callbacks.Callback):
    def __init__(self, prompt, generate_length, temperatures=(1.0,)):
        self.prompt = prompt
        self.generate_length = generate_length
        self.temperatures = temperatures

    def on_epoch_end(self, epoch, logs=None):
        for T in self.temperatures:
            print(f"\n== Temperature {T} ==")
            sentence = self.prompt
            for _ in range(self.generate_length):
                tokenized = text_vectorization([sentence])
                preds = self.model(tokenized)
                next_id = sample_next(preds[0, -1, :], temperature=T)
                next_token = index_to_token[next_id]
                sentence += " " + next_token
            print(sentence)

# Обучение
prompt = "This movie"
text_gen_callback = TextGenerator(prompt, 50, temperatures=(0.5, 1.0, 1.5))

model.fit(lm_dataset, epochs=20, callbacks=[text_gen_callback])