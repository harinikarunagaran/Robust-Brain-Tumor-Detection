import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
# Load pretrained ResNet-50
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
# Freeze the pretrained layers initially
base_model.trainable = True
# Add our classification layers
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(4, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output)
# Compile
model.compile(
    optimizer=Adam(learning_rate=0.00001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
# Display model structure
model.summary()
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# Dataset
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)
test_datagen = ImageDataGenerator(
    rescale=1./255
)
train_data = train_datagen.flow_from_directory(
    "Dataset/Training",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical"
)
test_data = test_datagen.flow_from_directory(
    "Dataset/Testing",
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical"
)
# Train the model
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=15
)
# Save the trained model
model.save("resnet50_brain_tumor.h5")
print("Model saved successfully!")