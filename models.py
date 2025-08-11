from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, Flatten, Dropout, TimeDistributed, BatchNormalization, MaxPooling1D, concatenate
from tensorflow.keras.utils import register_keras_serializable
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K

@register_keras_serializable()
class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                 initializer="uniform", trainable=True)
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                 initializer="uniform", trainable=True)
        super().build(input_shape)

    def call(self, x): 
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        return K.sum(output, axis=1)


def create_conv_lstm_model(input_shape=(10, 149), num_classes=3):
    model = Sequential([
        TimeDistributed(Conv1D(filters=64, kernel_size=3, activation='relu'), input_shape=input_shape),
        TimeDistributed(BatchNormalization()),
        TimeDistributed(MaxPooling1D(pool_size=2)),
        TimeDistributed(Flatten()),
        LSTM(128, return_sequences=True),
        BatchNormalization(),
        Dropout(0.5),
        LSTM(64),
        BatchNormalization(),
        Dropout(0.5),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

def create_ensemble_model(model_a, model_b, num_classes=3, trainable=False):
    # Make individual models non-trainable by default
    for layer in model_a.layers:
        layer.trainable = trainable
    for layer in model_b.layers:
        layer.trainable = trainable

    # Create the ensemble model
    ensemble_input_a = Input(shape=model_a.input_shape[1:])
    ensemble_input_b = Input(shape=model_b.input_shape[1:])

    output_a = model_a(ensemble_input_a)
    if isinstance(output_a, list):
        output_a = output_a[0]

    output_b = model_b(ensemble_input_b)
    if isinstance(output_b, list):
        output_b = output_b[0]

    # Concatenate the outputs of the two models
    concatenated_outputs = concatenate([output_a, output_b])

    # Add a dense layer for final classification
    x = Dense(64, activation='relu')(concatenated_outputs)
    x = Dropout(0.5)(x)
    ensemble_output = Dense(num_classes, activation='softmax')(x)

    ensemble_model = Model(inputs=[ensemble_input_a, ensemble_input_b], outputs=ensemble_output)
    return ensemble_model
