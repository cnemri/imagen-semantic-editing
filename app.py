import streamlit as st
import os
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List
import json

# Load environment variables from .env file
load_dotenv()

# --- Class Definitions ---
CLASS_LIST = {
    "backpack": 0, "umbrella": 1, "bag": 2, "tie": 3, "suitcase": 4, "case": 5,
    "bird": 6, "cat": 7, "dog": 8, "horse": 9, "sheep": 10, "cow": 11,
    "elephant": 12, "bear": 13, "zebra": 14, "giraffe": 15, "animal (other)": 16,
    "microwave": 17, "radiator": 18, "oven": 19, "toaster": 20, "storage tank": 21,
    "conveyor belt": 22, "sink": 23, "refrigerator": 24, "washer dryer": 25,
    "fan": 26, "dishwasher": 27, "toilet": 28, "bathtub": 29, "shower": 30,
    "tunnel": 31, "bridge": 32, "pier wharf": 33, "tent": 34, "building": 35,
    "ceiling": 36, "laptop": 37, "keyboard": 38, "mouse": 39, "remote": 40,
    "cell phone": 41, "television": 42, "floor": 43, "stage": 44, "banana": 45,
    "apple": 46, "sandwich": 47, "orange": 48, "broccoli": 49, "carrot": 50,
    "hot dog": 51, "pizza": 52, "donut": 53, "cake": 54, "fruit (other)": 55,
    "food (other)": 56, "chair (other)": 57, "armchair": 58, "swivel chair": 59,
    "stool": 60, "seat": 61, "couch": 62, "trash can": 63, "potted plant": 64,
    "nightstand": 65, "bed": 66, "table": 67, "pool table": 68, "barrel": 69,
    "desk": 70, "ottoman": 71, "wardrobe": 72, "crib": 73, "basket": 74,
    "chest of drawers": 75, "bookshelf": 76, "counter (other)": 77,
    "bathroom counter": 78, "kitchen island": 79, "door": 80, "light (other)": 81,
    "lamp": 82, "sconce": 83, "chandelier": 84, "mirror": 85, "whiteboard": 86,
    "shelf": 87, "stairs": 88, "escalator": 89, "cabinet": 90, "fireplace": 91,
    "stove": 92, "arcade machine": 93, "gravel": 94, "platform": 95,
    "playingfield": 96, "railroad": 97, "road": 98, "snow": 99,
    "sidewalk pavement": 100, "runway": 101, "terrain": 102, "book": 103,
    "box": 104, "clock": 105, "vase": 106, "scissors": 107, "plaything (other)": 108,
    "teddy bear": 109, "hair dryer": 110, "toothbrush": 111, "painting": 112,
    "poster": 113, "bulletin board": 114, "bottle": 115, "cup": 116,
    "wine glass": 117, "knife": 118, "fork": 119, "spoon": 120, "bowl": 121,
    "tray": 122, "range hood": 123, "plate": 124, "person": 125, "rider (other)": 126,
    "bicyclist": 127, "motorcyclist": 128, "paper": 129, "streetlight": 130,
    "road barrier": 131, "mailbox": 132, "cctv camera": 133, "junction box": 134,
    "traffic sign": 135, "traffic light": 136, "fire hydrant": 137,
    "parking meter": 138, "bench": 139, "bike rack": 140, "billboard": 141,
    "sky": 142, "pole": 143, "fence": 144, "railing banister": 145,
    "guard rail": 146, "mountain hill": 147, "rock": 148, "frisbee": 149,
    "skis": 150, "snowboard": 151, "sports ball": 152, "kite": 153,
    "baseball bat": 154, "baseball glove": 155, "skateboard": 156,
    "surfboard": 157, "tennis racket": 158, "net": 159, "base": 160,
    "sculpture": 161, "column": 162, "fountain": 163, "awning": 164,
    "apparel": 165, "banner": 166, "flag": 167, "blanket": 168, "curtain (other)": 169,
    "shower curtain": 170, "pillow": 171, "towel": 172, "rug floormat": 173,
    "vegetation": 174, "bicycle": 175, "car": 176, "autorickshaw": 177,
    "motorcycle": 178, "airplane": 179, "bus": 180, "train": 181, "truck": 182,
    "trailer": 183, "boat ship": 184, "slow wheeled object": 185, "river lake": 186,
    "sea": 187, "water (other)": 188, "swimming pool": 189, "waterfall": 190,
    "wall": 191, "window": 192, "window blind": 193
}
CLASS_NAMES = list(CLASS_LIST.keys())

# --- Pydantic Models for Structured Output ---
class EditSuggestion(BaseModel):
    object_name: str
    suggested_edit: str

class ImageAnalysis(BaseModel):
    edits: List[EditSuggestion]

# --- Gemini Client Initialization ---
try:
    client = genai.Client()
except Exception as e:
    st.error(f"Failed to initialize the Gemini client: {e}")
    st.stop()

# --- Streamlit UI ---
st.set_page_config(layout="wide")
st.title("Imagen 3.0 Semantic Image Editing")

# Create the 2x2 grid
col1, col2 = st.columns(2)

with col1:
    st.header("1. Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])
    if uploaded_file:
        st.image(uploaded_file, caption='Uploaded Image.', use_container_width=True)

with col2:
    st.header("2. Detected Objects & Edits")
    if uploaded_file:
        image_bytes = uploaded_file.getvalue()
        mime_type = uploaded_file.type
        
        file_id = uploaded_file.file_id
        if 'last_file_id' not in st.session_state or st.session_state.last_file_id != file_id:
            st.session_state.last_file_id = file_id
            st.session_state.edit_suggestions = {}
            st.session_state.detected_classes = []
            
            with st.spinner("Analyzing image and suggesting edits..."):
                try:
                    gemini_input_image = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
                    prompt = f"Analyze the image and identify all objects present from the following list. For each object, suggest a creative edit. Return your response as a JSON object with a key 'edits' which is a list of objects, each with 'object_name' and 'suggested_edit' keys. List of objects: {', '.join(CLASS_NAMES)}"
                    
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=[gemini_input_image, prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ImageAnalysis,
                        ),
                    )
                    
                    analysis_data = ImageAnalysis.model_validate_json(response.text)
                    st.session_state.edit_suggestions = {edit.object_name: edit.suggested_edit for edit in analysis_data.edits if edit.object_name in CLASS_NAMES}
                    st.session_state.detected_classes = list(st.session_state.edit_suggestions.keys())

                except (json.JSONDecodeError, Exception) as e:
                    st.error(f"Error analyzing image: {e}")
                    st.session_state.edit_suggestions = {}
                    st.session_state.detected_classes = []

        st.write(f"**Detected objects:** {', '.join(st.session_state.get('detected_classes', [])) if st.session_state.get('detected_classes', []) else 'None'}")

        selected_classes = st.multiselect(
            "Select objects to edit:",
            options=CLASS_NAMES,
            default=st.session_state.get('detected_classes', [])
        )

        edits = {}
        for obj_class in selected_classes:
            default_prompt = st.session_state.edit_suggestions.get(obj_class, "")
            edits[obj_class] = st.text_input(f"Edit for '{obj_class}':", value=default_prompt, key=f"edit_{obj_class}_{file_id}")

        edit_mode_options = {
            "Insertion": types.EditMode.EDIT_MODE_INPAINT_INSERTION,
            "Removal": types.EditMode.EDIT_MODE_INPAINT_REMOVAL,
        }
        selected_edit_mode_label = st.selectbox(
            "Select Edit Mode:",
            options=list(edit_mode_options.keys()),
            index=0
        )
        edit_mode_value = edit_mode_options[selected_edit_mode_label]

# --- Bottom row for final prompt and edited image ---
col3, col4 = st.columns(2)

with col3:
    st.header("3. Final Prompt")
    if uploaded_file and st.button("Generate Final Prompt and Edit Image"):
        if not selected_classes:
            st.warning("Please select at least one object class to edit.")
        else:
            prompt_parts = [f"for the {obj}, {edit}" for obj, edit in edits.items() if edit]
            if not prompt_parts:
                st.warning("Please provide at least one edit.")
            else:
                prompt_text = "Apply the following edits to the image: " + ", and ".join(prompt_parts) + "."
                st.text_area("Final Prompt", prompt_text, height=200)
                
                with st.spinner("Editing image... This may take a moment."):
                    try:
                        imagen_input_image = types.Image(image_bytes=image_bytes, mime_type=mime_type)
                        segmentation_classes = [CLASS_LIST[name] for name in selected_classes]

                        raw_ref_image = types.RawReferenceImage(
                            reference_id=1,
                            reference_image=imagen_input_image,
                        )

                        mask_ref_image = types.MaskReferenceImage(
                            reference_id=2,
                            config=types.MaskReferenceConfig(
                                mask_mode=types.MaskReferenceMode.MASK_MODE_SEMANTIC,
                                segmentation_classes=segmentation_classes,
                            ),
                        )

                        result = client.models.edit_image(
                            model='imagen-3.0-capability-001',
                            prompt=prompt_text,
                            reference_images=[raw_ref_image, mask_ref_image],
                            config=types.EditImageConfig(
                                edit_mode=edit_mode_value,
                                number_of_images=1,
                            )
                        )
                        
                        st.session_state.result = result

                    except Exception as e:
                        st.error(f"An error occurred during image editing: {e}")

with col4:
    st.header("4. Edited Image")
    if 'result' in st.session_state and st.session_state.result:
        result = st.session_state.result
        if result.generated_images:
            for gen_image in result.generated_images:
                if gen_image.image:
                    st.image(gen_image.image.image_bytes, caption='Edited Image', use_container_width=True)
                else:
                    st.warning(f"Image generation failed. Reason: {gen_image.rai_filtered_reason}")
        else:
            st.error("Image editing failed to produce a result.")
