import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from data_preprocessing import preprocess_image

def load_and_preprocess_image(image_file):
    img = Image.open(image_file)
    img = np.array(img)
    img = preprocess_image(img)
    return np.expand_dims(img, axis=0)

def main():
    st.title('Eye Disease Classification')
    st.write('Upload a fundus image for disease detection')
    
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        # Make prediction
        if st.button('Predict'):
            # Load model
            model = load_model('model.h5')
            
            # Preprocess image
            processed_image = load_and_preprocess_image(uploaded_file)
            
            # Get prediction
            prediction = model.predict(processed_image)
            
            # Class labels
            classes = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
            predicted_class = classes[np.argmax(prediction)]
            confidence = np.max(prediction) * 100
            
            st.write(f'Prediction: {predicted_class}')
            st.write(f'Confidence: {confidence:.2f}%')

if __name__ == '__main__':
    main()