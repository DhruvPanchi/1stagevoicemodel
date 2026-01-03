from keras import layers, models

def build_command_model():
    model = models.Sequential([
        layers.Input(shape=(374, 129, 1)),
        layers.Resizing(32, 32),
        layers.Normalization(),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(5, activation="linear"),
    ])
    return model
