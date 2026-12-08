from tensorflow.keras.preprocessing.image import ImageDataGenerator
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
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
target_size=IMG_SIZE,
batch_size=BATCH_SIZE,
class_mode="categorical"
)

test_data = test_datagen.flow_from_directory(
"Dataset/Testing",
target_size=IMG_SIZE,
batch_size=BATCH_SIZE,
class_mode="categorical"
)

print("Classes:", train_data.class_indices)
print("Training images:", train_data.samples)
print("Testing images:", test_data.samples)
