import tensorflow as tf
import numpy as np
from keras.preprocessing import image

# Load the trained model
classifierLoad = tf.keras.models.load_model('model.h5')

# Load and preprocess the test image
test_image = image.load_img('c1.jpg', target_size=(200, 200))
test_image = image.img_to_array(test_image)   # Convert to array
test_image = test_image / 255.0               # Normalize like training data
test_image = np.expand_dims(test_image, axis=0)  # Add batch dimension

# Make prediction
result = classifierLoad.predict(test_image)

# Interpret prediction
if result[0][0] > 0.5:
    print("Dog")
else:
    print("Cat")
