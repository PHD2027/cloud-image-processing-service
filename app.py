import streamlit as st
import numpy as np
import pywt
from scipy.linalg import hadamard
import pandas as pd
import cv2
import plotly.express as px
import time
from skimage.metrics import structural_similarity
from PIL import Image
from supabase import create_client
from skimage.measure import shannon_entropy
from io import BytesIO

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Cloud Image Processing Service",
    page_icon="🖼️",
    layout="wide"
)

# --------------------------------------------------
# 2. Supabase connection
# --------------------------------------------------

def get_supabase_client():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_ANON_KEY"]
    )


# --------------------------------------------------
# 3. Session state initialization
# --------------------------------------------------

if "supabase" not in st.session_state:
    st.session_state.supabase = get_supabase_client()

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_page" not in st.session_state:
    st.session_state.auth_page = "Login"

# إضافة حالة التنقل بين صفحات المنصة
if "current_page" not in st.session_state:
    st.session_state.current_page = "Dashboard"

if "auth_message" not in st.session_state:
    st.session_state.auth_message = None

supabase = st.session_state.supabase


# --------------------------------------------------
# 4. Authentication messages
# --------------------------------------------------

def show_message():
    message = st.session_state.get("auth_message")

    if message:
        message_type, message_text = message

        if message_type == "success":
            st.success(message_text)
        elif message_type == "error":
            st.error(message_text)
        else:
            st.info(message_text)


# --------------------------------------------------
# 5. Login
# --------------------------------------------------



def login_page():

    st.subheader("Login to Your Account")

    with st.form("login_form"):

        email = st.text_input("Email Address")

        password = st.text_input(
            "Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Login",
            use_container_width=True
        )

        if submitted:

            try:
                response = supabase.auth.sign_in_with_password({
                    "email": email.strip(),
                    "password": password
                })

                st.session_state.user = response.user
                st.session_state.auth_message = None
                st.rerun()

            except Exception:
                st.error("Login failed. Please check your email and password.")
                
    col1, col2 = st.columns(2)

    with col1:
        if st.button("Create Account"):
            st.session_state.auth_page = "Register"
            st.rerun()

    with col2:
        if st.button("Forgot Password?"):
            st.session_state.auth_page = "Forgot Password"
            st.rerun()

# --------------------------------------------------
# 6. Registration
# --------------------------------------------------

def register_page():

    st.subheader("Create a New Account")

    with st.form("register_form"):

        email = st.text_input("Email Address")

        password = st.text_input(
            "Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Register",
            use_container_width=True
        )

        if submitted:

            if not email.strip():
                st.error("Please enter your email address.")

            elif len(password) < 8:
                st.error("Password must contain at least 8 characters.")

            elif password != confirm_password:
                st.error("Passwords do not match.")

            else:

                try:
                    response = supabase.auth.sign_up({
                        "email": email.strip(),
                        "password": password
                    })

                    st.success(
                        "Registration successful. "
                        "Please check your email to confirm your account."
                    )

                except Exception as e:
                    st.error(f"Registration failed: {e}")

    if st.button("Back to Login"):
        st.session_state.auth_page = "Login"
        st.rerun()


# --------------------------------------------------
# 7. Password recovery
# --------------------------------------------------


def forgot_password_page():

    st.subheader("Reset Your Password")

    email = st.text_input("Registered Email Address")

    if st.button("Send Password Reset Email"):

        if not email.strip():

            st.error("Please enter your email address.")

        else:

            try:

                supabase.auth.reset_password_for_email(
                    email.strip(),
                    options={
                        "redirect_to": st.secrets["APP_URL"]
                    }
                )

                st.success(
                    "If the account is eligible, "
                    "a password reset email will be sent."
                )

            except Exception as e:

                st.error("Password reset failed.")
                st.write("Error type:", type(e).__name__)
                st.write("Error details:", str(e))

    if st.button("Back to Login"):

        st.session_state.auth_page = "Login"
        st.rerun()
#----------------

# --------------------------------------------------
# 7.1. Password update after recovery
# --------------------------------------------------

def update_password_page():

    st.subheader("Create a New Password")

    with st.form("update_password_form"):

        new_password = st.text_input(
            "New Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm New Password",
            type="password"
        )

        submitted = st.form_submit_button(
            "Update Password",
            use_container_width=True
        )

        if submitted:

            if len(new_password) < 8:
                st.error("Password must contain at least 8 characters.")

            elif new_password != confirm_password:
                st.error("Passwords do not match.")

            else:

                try:
                    response = supabase.auth.update_user({
                        "password": new_password
                    })

                    st.session_state.user = response.user
                    st.session_state.auth_page = "Login"
                    st.success("Password updated successfully.")

                except Exception:
                    st.error(
                        "Unable to update password. "
                        "Please request a new reset link."
                    )


# --------------------------------------------------
# 7.2. Email confirmation and password recovery callback
# --------------------------------------------------

def handle_auth_callback():

    token_hash = st.query_params.get("token_hash")
    auth_type = st.query_params.get("type")

    if not token_hash or not auth_type:
        return

    if auth_type not in ("email", "recovery"):
        return

    try:

        response = supabase.auth.verify_otp({
            "token_hash": token_hash,
            "type": auth_type
        })

        if auth_type == "email":

            st.session_state.user = response.user
            st.session_state.auth_message = (
                "success",
                "Email confirmed successfully. You can now access your account."
            )
            st.session_state.auth_page = "Login"

        elif auth_type == "recovery":

            st.session_state.user = response.user
            st.session_state.auth_page = "Update Password"

        st.query_params.clear()

    except Exception:

        st.session_state.auth_message = (
            "error",
            "The confirmation or recovery link is invalid or has expired."
        )

        st.query_params.clear()

#----------------
# --------------------------------------------------
# Mean Filter Algorithm
# --------------------------------------------------

def apply_mean_filter(image, kernel_size=3):

    image_array = np.array(image)

    filtered_image = cv2.blur(
        image_array,
        (kernel_size, kernel_size)
    )

    return Image.fromarray(filtered_image)
#---------------------------------------------------
# Median Filter Algorithm
#---------------------------------------------------
def apply_median_filter(image, kernel_size=3):

    image_array = np.array(image.convert("RGB"))

    filtered_image = cv2.medianBlur(
        image_array,
        kernel_size
    )

    return Image.fromarray(filtered_image)
#---------------------------------------------------
# Gaussian Filter Algorithm
#---------------------------------------------------
def apply_gaussian_filter(image, kernel_size=3, sigma=1.0):
    image_array = np.array(image.convert("RGB"))

    filtered_image = cv2.GaussianBlur(
        image_array,
        (kernel_size, kernel_size),
        sigmaX=sigma
    )

    return Image.fromarray(filtered_image)
    
# --------------------------------------------------
# Image Enhancement Algorithms
# --------------------------------------------------

def apply_histogram_equalization(image):

    image_array = np.array(image.convert("RGB"))

    # Convert RGB image to YCrCb color space
    ycrcb_image = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2YCrCb
    )

    # Apply histogram equalization to luminance channel
    ycrcb_image[:, :, 0] = cv2.equalizeHist(
        ycrcb_image[:, :, 0]
    )

    # Convert back to RGB
    enhanced_image = cv2.cvtColor(
        ycrcb_image,
        cv2.COLOR_YCrCb2RGB
    )

    return Image.fromarray(enhanced_image)


def apply_clahe(image, clip_limit=2.0, tile_grid_size=8):

    image_array = np.array(image.convert("RGB"))

    # Convert RGB image to LAB color space
    lab_image = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2LAB
    )

    # Create CLAHE object
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(tile_grid_size, tile_grid_size)
    )

    # Apply CLAHE to luminance channel
    lab_image[:, :, 0] = clahe.apply(
        lab_image[:, :, 0]
    )

    # Convert back to RGB
    enhanced_image = cv2.cvtColor(
        lab_image,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(enhanced_image)
# --------------------------------------------------
# Discrete Fourier Transform (DFT)
# --------------------------------------------------

def apply_dft(image):

    gray_image = np.array(
        image.convert("L")
    ).astype(np.float32)

    # Apply DFT
    dft = cv2.dft(
        gray_image,
        flags=cv2.DFT_COMPLEX_OUTPUT
    )

    # Shift zero frequency to the center
    dft_shift = np.fft.fftshift(
        dft,
        axes=(0, 1)
    )

    # Calculate magnitude spectrum
    magnitude = cv2.magnitude(
        dft_shift[:, :, 0],
        dft_shift[:, :, 1]
    )

    magnitude_spectrum = 20 * np.log(
        magnitude + 1
    )

    # Normalize spectrum
    spectrum = cv2.normalize(
        magnitude_spectrum,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # Apply Inverse DFT
    inverse_shift = np.fft.ifftshift(
        dft_shift,
        axes=(0, 1)
    )

    reconstructed = cv2.idft(
        inverse_shift,
        flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )

    reconstructed = np.clip(
        reconstructed,
        0,
        255
    ).astype(np.uint8)

    return (
        Image.fromarray(spectrum),
        Image.fromarray(reconstructed)
    )    
# --------------------------------------------------
# Discrete Cosine Transform (DCT)
# --------------------------------------------------

def apply_dct(image):

    # Convert image to grayscale
    gray_image = np.array(
        image.convert("L")
    ).astype(np.float32)

    # Apply 2D DCT
    dct_coefficients = cv2.dct(
        gray_image
    )

    # Calculate DCT coefficient statistics
    print_values = {
        "DCT Minimum": float(np.min(dct_coefficients)),
        "DCT Maximum": float(np.max(dct_coefficients)),
        "DCT Mean": float(np.mean(dct_coefficients)),
        "DC Coefficient": float(dct_coefficients[0, 0])
    }
      

    # Prepare DCT coefficients for visualization
    magnitude = np.log1p(
        np.abs(dct_coefficients)
    )
    
    # Exclude DC coefficient from visualization
    magnitude[0, 0] = 0
    
    # Calculate percentile limits
    lower_limit = np.percentile(magnitude, 1)
    upper_limit = np.percentile(magnitude, 99)
    
    # Apply percentile normalization
    magnitude = np.clip(
        magnitude,
        lower_limit,
        upper_limit
    )
    
    coefficient_image = (
        (magnitude - lower_limit) /
        (upper_limit - lower_limit + 1e-8) * 255
    ).astype(np.uint8)

    # Apply Inverse DCT
    reconstructed = cv2.idct(
        dct_coefficients
    )

    reconstructed = np.clip(
        reconstructed,
        0,
        255
    ).astype(np.uint8)

    return (
        Image.fromarray(coefficient_image),
        Image.fromarray(reconstructed),
        print_values
    )
# --------------------------------------------------
# Discrete Wavelet Transform (DWT)
# --------------------------------------------------

def apply_dwt(image):

    gray_image = np.array(image.convert("L")).astype(np.float32)

    # Get original image dimensions
    height, width = gray_image.shape

    coefficients = pywt.dwt2(gray_image, "haar")

    LL, (LH, HL, HH) = coefficients

    reconstructed = pywt.idwt2(coefficients, "haar")

    # Crop reconstructed image to original dimensions
    reconstructed = reconstructed[:height, :width]

    reconstructed = np.clip(
        reconstructed, 0, 255
    ).astype(np.uint8)

    return (
        LL,
        LH,
        HL,
        HH,
        Image.fromarray(reconstructed)
    )
# --------------------------------------------------
# Convert DWT Coefficients for Visualization
# --------------------------------------------------
    
def normalize_dwt_coefficients(coefficients):
    
    magnitude = np.abs(coefficients)
    
    lower_limit = np.min(magnitude)
    upper_limit = np.percentile(magnitude, 99)
    
    normalized = np.clip(
        magnitude,
        lower_limit,
        upper_limit
    )
    
    normalized = (
        (normalized - lower_limit) /
        (upper_limit - lower_limit + 1e-8) * 255
    ).astype(np.uint8)
    
    return Image.fromarray(normalized)
# --------------------------------------------------
# Walsh-Hadamard Transform (WHT)
# --------------------------------------------------

def apply_wht(image):

    # Convert image to grayscale
    gray_image = np.array(
        image.convert("L")
    ).astype(np.float32)

    # Get image dimensions
    height, width = gray_image.shape

    # Calculate the next power of 2
    new_height = 2 ** int(np.ceil(np.log2(height)))
    new_width = 2 ** int(np.ceil(np.log2(width)))

    # Resize dimensions using zero padding
    padded_image = np.zeros(
        (new_height, new_width),
        dtype=np.float32
    )

    padded_image[:height, :width] = gray_image

    # Generate Hadamard matrices
    H_row = hadamard(new_height).astype(np.float32)
    H_col = hadamard(new_width).astype(np.float32)

    # Normalize Hadamard matrices
    H_row /= np.sqrt(new_height)
    H_col /= np.sqrt(new_width)

    # Apply 2D WHT
    coefficients = (
        H_row @ padded_image @ H_col
    )

    # Prepare coefficient visualization
    magnitude = np.log1p(
        np.abs(coefficients)
    )

    lower_limit = np.percentile(magnitude, 1)
    upper_limit = np.percentile(magnitude, 99)

    magnitude = np.clip(
        magnitude,
        lower_limit,
        upper_limit
    )

    coefficient_image = (
        (magnitude - lower_limit) /
        (upper_limit - lower_limit + 1e-8) * 255
    ).astype(np.uint8)

    # Apply Inverse WHT
    reconstructed = (
        H_row.T @ coefficients @ H_col.T
    )

    # Remove padding
    reconstructed = reconstructed[:height, :width]

    reconstructed = np.clip(
        reconstructed,
        0,
        255
    ).astype(np.uint8)

    return (
        Image.fromarray(coefficient_image),
        Image.fromarray(reconstructed)
    )    
# --------------------------------------------------
# Gaussian Noise Generation
# --------------------------------------------------

def add_gaussian_noise(image, mean=0.0, sigma=25.0):

    image_array = np.array(
        image.convert("RGB")
    ).astype(np.float32)

    noise = np.random.normal(
        mean,
        sigma,
        image_array.shape
    )

    noisy_image = image_array + noise

    noisy_image = np.clip(
        noisy_image,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(noisy_image)

# --------------------------------------------------
# Image Quality Evaluation Metrics
# --------------------------------------------------

# Calculate MSE
def calculate_mse(original_image, processed_image):

    original = np.array(
        original_image.convert("RGB")
    ).astype(np.float64)

    processed = np.array(
        processed_image.convert("RGB")
    ).astype(np.float64)

  
    
    mse = np.mean((original - processed) ** 2)

    return mse

# Calculate PSNR
def calculate_psnr(original_image, processed_image):

    mse = calculate_mse(original_image, processed_image)

    if mse == 0:
        return float("inf")

    max_pixel = 255.0

    psnr = 10 * np.log10((max_pixel ** 2) / mse)

    return psnr


# --------------------------------------------------
# SSIM - Structural Similarity Index
# --------------------------------------------------

def calculate_ssim(original_image, processed_image):

    original = np.array(
        original_image.convert("RGB")
    )

    processed = np.array(
        processed_image.convert("RGB")
    )

    ssim_value = structural_similarity(
        original,
        processed,
        channel_axis=2,
        data_range=255
    )

    return ssim_value
# --------------------------------------------------
# Global Contrast Measurement
# --------------------------------------------------

def calculate_contrast(image):

    gray_image = np.array(
        image.convert("L")
    ).astype(np.float64)

    contrast = np.std(gray_image)

    return contrast
# --------------------------------------------------
# Image Entropy Measurement
# --------------------------------------------------
def calculate_entropy(image):

    gray_image = np.array(image.convert("L"))

    entropy = shannon_entropy(gray_image)

    return entropy  
# --------------------------------------------------
# Image Statistical Analysis
# --------------------------------------------------
def calculate_image_statistics(image):

    gray_image = np.array(
        image.convert("L")
    ).astype(np.float64)

    statistics = {
        "Mean Intensity": np.mean(gray_image),
        "Standard Deviation": np.std(gray_image),
        "Minimum Intensity": np.min(gray_image),
        "Maximum Intensity": np.max(gray_image),
        "Median Intensity": np.median(gray_image)
    }

    return statistics    
#----------------------------------------------------
# JPEG Compression (Lossy Compression)
#-----------------------------------------------------

def apply_jpeg_compression(image, quality=75):

    # Convert image to RGB
    image_rgb = image.convert("RGB")

    # Create an in-memory buffer
    buffer = BytesIO()

    # Save image using JPEG compression
    image_rgb.save(
        buffer,
        format="JPEG",
        quality=quality
    )

    # Get compressed file size in bytes
    compressed_size = buffer.tell()

    # Rewind buffer
    buffer.seek(0)

    # Reconstruct image from compressed JPEG data
    compressed_image = Image.open(buffer).convert("RGB")

    return compressed_image, compressed_size
    
#-----------------------------------------------------
# PNG Compression (Lossless Compression)
#-----------------------------------------------------

def apply_png_compression(image, compress_level=6):

    # Convert image to RGB
    image_rgb = image.convert("RGB")

    # Create an in-memory buffer
    buffer = BytesIO()

    # Save image using PNG compression
    image_rgb.save(
        buffer,
        format="PNG",
        compress_level=compress_level
    )

    # Get compressed file size in bytes
    compressed_size = buffer.tell()

    # Rewind buffer
    buffer.seek(0)

    # Reconstruct image from compressed PNG data
    compressed_image = Image.open(buffer).convert("RGB")

    return compressed_image, compressed_size

#-----------------------------------------------------
# Wavelet-Based Compression
#-----------------------------------------------------

def apply_wavelet_compression(image, wavelet="haar", threshold=20):

    image_array = np.array(
        image.convert("L")
    ).astype(np.float32)

    LL, (LH, HL, HH) = pywt.dwt2(
        image_array, wavelet
    )

    LH_compressed = pywt.threshold(
        LH, threshold, mode="soft"
    )

    HL_compressed = pywt.threshold(
        HL, threshold, mode="soft"
    )

    HH_compressed = pywt.threshold(
        HH, threshold, mode="soft"
    )

    # Store compressed wavelet coefficients
    buffer = BytesIO()

    np.savez_compressed(
        buffer,
        LL=LL,
        LH=LH_compressed,
        HL=HL_compressed,
        HH=HH_compressed
    )

    compressed_size = buffer.tell()

    # Reconstruct the image
    reconstructed = pywt.idwt2(
        (
            LL,
            (
                LH_compressed,
                HL_compressed,
                HH_compressed
            )
        ),
        wavelet
    )

    height, width = image_array.shape

    reconstructed = reconstructed[:height, :width]

    reconstructed = np.clip(
        reconstructed, 0, 255
    ).astype(np.uint8)

    return Image.fromarray(reconstructed), compressed_size


#-----------------------------------------------------
# Experiments Page
#------------------------------------------------------

def experiments_page():

    st.title("Experiments")

    st.write(
        "Configure and run digital image processing experiments."
    )

    st.divider()

    # Check uploaded image
    if "uploaded_image" not in st.session_state:

        st.warning(
            "Please upload an image before starting an experiment."
        )
        return

    original_image = st.session_state.uploaded_image

    # --------------------------------------------------
    # Step 1: Select Experiment Mode
    # --------------------------------------------------

    st.subheader("Step 1: Select Experiment Mode")

    experiment_mode = st.selectbox(
        "Choose the experiment type:",
        [
            "Single Algorithm Processing",
            "Sequential Processing",
            "Multiple / Parallel Processing"
        ]
    )
    #----------------------------
    #مسح نتائج ال mode السابق لنفس الصورة
    #-----------------------------
    
    # Clear previous experiment results when mode changes
    previous_mode = st.session_state.get("previous_experiment_mode")

    if previous_mode != experiment_mode:

        result_keys = [
            "experiment_result",
            "experiment_name",
            "experiment_processing_time",

            "sequential_stage_results",
            "sequential_final_image",
            "sequential_total_time",

            "sequential_noisy_image",
            "sequential_filtered_image",
            "sequential_median_image",
            "sequential_gaussian_image",

            "sequential_noise_time",
            "sequential_filter_time",
            "sequential_median_time",
            "sequential_gaussian_time",

            "multiple_results",
            "multiple_processing_times",
            "dft_spectrum",
            "dct_statistics",
            "dct_coefficients",
            "dwt_LL",
            "dwt_LH",
            "dwt_HL",
            "dwt_HH",
            "wht_coefficients"
        ]

        for key in result_keys:
            st.session_state.pop(key, None)

        st.session_state.previous_experiment_mode = experiment_mode

    st.divider()

    # --------------------------------------------------
    # Step 2: Single Algorithm Processing
    # --------------------------------------------------

    if experiment_mode == "Single Algorithm Processing":

        st.subheader("Step 2: Select an Algorithm")

        algorithm_category = st.selectbox(
            "Choose Algorithm Category:",
            [
                "Image Denoising",
                "Image Enhancement",
                "Transform Methods",
                "Image Compression"
            ],
            key="single_algorithm_category"
        )

        if algorithm_category == "Image Denoising":

            algorithm_options = [
                "Gaussian Noise",
                "Mean Filter",
                "Median Filter",
                "Gaussian Filter"
            ]

        elif algorithm_category == "Image Enhancement":

            algorithm_options = [
                "Histogram Equalization",
                "CLAHE"
            ]

        elif algorithm_category == "Transform Methods":

            algorithm_options = [
                "Discrete Fourier Transform (DFT)",
                "Discrete Cosine Transform (DCT)",
                "Discrete Wavelet Transform (DWT)",
                "Walsh-Hadamard Transform (WHT)"
            ]
                   
        #----------------------------
        # Image Compression Parameters
        #------------------------------
        elif algorithm_category == "Image Compression":

            algorithm_options = [
                "JPEG Compression",
                "PNG Compression",
                "Wavelet-Based Compression"
            ]
        algorithm = st.selectbox(
            "Choose an algorithm:",
            algorithm_options,
            key="single_algorithm_selection"
        )

        #--------------------------
        # Gaussian Noise Parameters
        #--------------------------
        if algorithm == "Gaussian Noise":

            st.subheader("Gaussian Noise Parameters")

            sigma = st.slider(
                "Noise Standard Deviation (Sigma)",
                min_value=5,
                max_value=75,
                value=25,
                step=5
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()
                result = add_gaussian_noise(
                    original_image,
                    mean=0.0,
                    sigma=float(sigma)
                )
                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image affected by Gaussian Noise"
                )

                st.session_state.experiment_sigma = sigma
                st.session_state.experiment_processing_time = (
                    processing_time
                )

        #-----------------------
        # Mean Filter Parameters
        #-----------------------
        elif algorithm == "Mean Filter":

            st.subheader("Mean Filter Parameters")

            kernel_size = st.select_slider(
                "Kernel Size",
                options=[3, 5, 7, 9, 11],
                value=3
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()
                result = apply_mean_filter(
                    original_image.convert("RGB"),
                    kernel_size=kernel_size
                )
                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000
                

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image processed using Mean Filter"
                )

                st.session_state.experiment_kernel = kernel_size
                st.session_state.experiment_processing_time = (
                    processing_time
                )
        #-------------------------
        # Median Filter Parameters
        #-------------------------
        elif algorithm == "Median Filter":

            st.subheader("Median Filter Parameters")

            kernel_size = st.select_slider(
                "Kernel Size",
                options=[3, 5, 7, 9, 11],
                value=3,
                key="median_kernel"
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                result = apply_median_filter(
                    original_image,
                    kernel_size=kernel_size
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image processed using Median Filter"
                )

                st.session_state.experiment_kernel = kernel_size

                st.session_state.experiment_processing_time = (
                    processing_time
                )  
        #---------------------------
        # Gaussian Filter Parameters
        #---------------------------
        elif algorithm == "Gaussian Filter":

            st.subheader("Gaussian Filter Parameters")

            gaussian_kernel_size = st.select_slider(
                "Kernel Size",
                options=[3, 5, 7, 9, 11],
                value=3,
                key="single_gaussian_kernel"
            )

            gaussian_sigma = st.slider(
                "Sigma",
                min_value=0.1,
                max_value=5.0,
                value=1.0,
                step=0.1,
                key="single_gaussian_sigma"
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                result = apply_gaussian_filter(
                    original_image,
                    kernel_size=gaussian_kernel_size,
                    sigma=gaussian_sigma
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image processed using Gaussian Filter"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                ) 
        #-----------------------        
        # Histogram Equalization
        #------------------------
        elif algorithm == "Histogram Equalization":

            st.subheader("Histogram Equalization")

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                result = apply_histogram_equalization(
                    original_image
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image enhanced using Histogram Equalization"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )
        #-----------------------
        # CLAHE
        #-----------------------
        elif algorithm == "CLAHE":

            st.subheader("CLAHE Parameters")

            clip_limit = st.slider(
                "Clip Limit",
                min_value=1.0,
                max_value=5.0,
                value=2.0,
                step=0.5,
                key="single_clahe_clip"
            )

            tile_grid_size = st.select_slider(
                "Tile Grid Size",
                options=[4, 6, 8, 10, 12],
                value=8,
                key="single_clahe_tile"
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                result = apply_clahe(
                    original_image,
                    clip_limit=clip_limit,
                    tile_grid_size=tile_grid_size
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image enhanced using CLAHE"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )

        
        # ------------------------
        # JPEG Compression
        # ------------------------

        elif algorithm == "JPEG Compression":

            st.subheader("JPEG Compression Parameters")

            jpeg_quality = st.slider(
                "JPEG Compression Quality",
                min_value=10,
                max_value=100,
                value=75,
                step=5,
                key="single_jpeg_quality"
            )

            st.caption(
                "Lower quality values generally produce "
                "smaller files with greater quality loss."
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                result, compressed_size = apply_jpeg_compression(
                    original_image,
                    quality=jpeg_quality
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.experiment_result = result

                st.session_state.experiment_name = (
                    "Image Compressed using JPEG"
                )

                st.session_state.experiment_jpeg_quality = (
                    jpeg_quality
                )

                st.session_state.experiment_compressed_size_bytes = (
                    compressed_size
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )

        
        # ------------------------
        # PNG Compression
        # ------------------------
        
        elif algorithm == "PNG Compression":
        
            st.subheader("PNG Compression Parameters")
        
            compress_level = st.slider(
                "PNG Compression Level",
                min_value=0,
                max_value=9,
                value=6,
                step=1,
                key="single_png_compress_level"
            )
        
            st.caption(
                "Higher compression levels may reduce file size "
                "but require more processing time. "
                "PNG compression is lossless."
            )
        
            if st.button("Run Experiment"):
        
                start_time = time.perf_counter()
        
                result, compressed_size = apply_png_compression(
                    original_image,
                    compress_level=compress_level
                )
        
                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000
        
                st.session_state.experiment_result = result
        
                st.session_state.experiment_name = (
                    "Image Compressed using PNG"
                )
        
                st.session_state.experiment_png_compress_level = (
                    compress_level
                )
        
                st.session_state.experiment_compressed_size_bytes = (
                    compressed_size
                )
        
                st.session_state.experiment_processing_time = (
                    processing_time
                )

        
        # ------------------------
        # Wavelet-Based Compression
        # ------------------------
        
        elif algorithm == "Wavelet-Based Compression":
        
            st.subheader("Wavelet Compression Parameters")
        
            wavelet_threshold = st.slider(
                "Wavelet Threshold",
                min_value=0,
                max_value=100,
                value=20,
                step=5,
                key="single_wavelet_threshold"
            )
        
            st.caption(
                "Higher threshold values remove more detail "
                "coefficients and may increase compression "
                "at the expense of image quality."
            )
        
            if st.button("Run Experiment"):
        
                start_time = time.perf_counter()
        
                result, compressed_size = apply_wavelet_compression(
                    original_image,
                    wavelet="haar",
                    threshold=wavelet_threshold
                )
        
                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000
        
                st.session_state.experiment_result = result
        
                st.session_state.experiment_name = (
                    "Image Compressed using Wavelet"
                )
        
                st.session_state.experiment_wavelet_threshold = (
                    wavelet_threshold
                )

                st.session_state.experiment_compressed_size_bytes = (
                    compressed_size
                )
        
                st.session_state.experiment_processing_time = (
                    processing_time
                )

        # ---------------------------------
        # Discrete Fourier Transform (DFT)
        # ---------------------------------

        elif algorithm == "Discrete Fourier Transform (DFT)":

            st.subheader("Discrete Fourier Transform (DFT)")

            st.write(
                "Transform the image into the frequency domain "
                "and reconstruct it using Inverse DFT."
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                spectrum, reconstructed = apply_dft(
                    original_image
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.dft_spectrum = spectrum

                st.session_state.experiment_result = reconstructed

                st.session_state.experiment_name = (
                    "Image Reconstructed using Inverse DFT"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )
        # --------------------------------
        # Discrete Cosine Transform (DCT)
        # --------------------------------

        elif algorithm == "Discrete Cosine Transform (DCT)":

            st.subheader("Discrete Cosine Transform (DCT)")

            st.write(
                "Transform the image into cosine frequency "
                "coefficients and reconstruct it using Inverse DCT."
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                coefficient_image, reconstructed, dct_statistics = apply_dct(
                    original_image
                )
                st.session_state.dct_statistics = dct_statistics

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.dct_coefficients = (
                    coefficient_image
                )

                st.session_state.experiment_result = reconstructed

                st.session_state.experiment_name = (
                    "Image Reconstructed using Inverse DCT"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )
        # ---------------------------------
        # Discrete Wavelet Transform (DWT)
        # ---------------------------------

        elif algorithm == "Discrete Wavelet Transform (DWT)":

            st.subheader("Discrete Wavelet Transform (DWT)")

            st.write(
                "Decompose the image into four wavelet "
                "components (LL, LH, HL, HH) using Haar Wavelet."
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                LL, LH, HL, HH, reconstructed = apply_dwt(
                    original_image
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.dwt_LL = LL
                st.session_state.dwt_LH = LH
                st.session_state.dwt_HL = HL
                st.session_state.dwt_HH = HH

                st.session_state.experiment_result = reconstructed

                st.session_state.experiment_name = (
                    "Image Reconstructed using Inverse DWT"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )
        # ------------------------------
        # Walsh-Hadamard Transform (WHT)
        # ------------------------------

        elif algorithm == "Walsh-Hadamard Transform (WHT)":

            st.subheader("Walsh-Hadamard Transform (WHT)")

            st.write(
                "Transform the image into Walsh-Hadamard "
                "frequency coefficients and reconstruct it "
                "using Inverse WHT."
            )

            if st.button("Run Experiment"):

                start_time = time.perf_counter()

                coefficient_image, reconstructed = apply_wht(
                    original_image
                )

                processing_time = (
                    time.perf_counter() - start_time
                ) * 1000

                st.session_state.wht_coefficients = (
                    coefficient_image
                )

                st.session_state.experiment_result = (
                    reconstructed
                )

                st.session_state.experiment_name = (
                    "Image Reconstructed using Inverse WHT"
                )

                st.session_state.experiment_processing_time = (
                    processing_time
                )
        # ------------------------
        # Step 3: Display Results
        # ------------------------

        if "experiment_result" in st.session_state:

            st.divider()

            st.subheader("Experiment Results")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    original_image,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.image(
                    st.session_state.experiment_result,
                    caption=st.session_state.experiment_name,
                    use_container_width=True
                )

            
            # JPEG Compression Information
            if algorithm in [
                "JPEG Compression",
                "PNG Compression",
                "Wavelet-Based Compression"
            ]:

                if algorithm == "Wavelet-Based Compression":
                
                    original_size = (
                        np.array(original_image.convert("L")).nbytes
                    )
                
                else:
                
                    original_size = st.session_state.original_file_size
                compressed_size = (
                    st.session_state.experiment_compressed_size_bytes
                )

                compression_ratio = (
                    original_size / compressed_size
                    if compressed_size > 0 else 0
                )

                space_saving = (
                    (1 - compressed_size / original_size) * 100
                    if original_size > 0 else 0
                )

                st.divider()

                st.subheader(
                    f"{algorithm} Evaluation"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Original Image Size",
                    f"{original_size / 1024:.2f} KB"
                )

                col2.metric(
                    "Compressed Image Size",
                    f"{compressed_size / 1024:.2f} KB"
                )

                col3.metric(
                    "Compression Ratio",
                    f"{compression_ratio:.2f}:1"
                )

                st.metric(
                    "Space Saving",
                    f"{space_saving:.2f}%"
                )

                st.metric(
                    "Processing Time",
                    f"{st.session_state.experiment_processing_time:.2f} ms"
                )

            # Image Quality Evaluation

            mse = calculate_mse(
                original_image,
                st.session_state.experiment_result
            )
            
            psnr = calculate_psnr(
                original_image,
                st.session_state.experiment_result
            )
            
            ssim = calculate_ssim(
                original_image,
                st.session_state.experiment_result
            )
            
            st.divider()
            
            st.subheader("Image Quality Evaluation")
            
            col1, col2, col3 = st.columns(3)
            
            col1.metric("MSE", f"{mse:.4f}")
            
            col2.metric(
                "PSNR",
                f"{psnr:.2f} dB" if np.isfinite(psnr) else "Infinity"
            )
            
            col3.metric("SSIM", f"{ssim:.4f}")
            # Display Frequency Spectrum
            if (
                "dft_spectrum" in st.session_state
                and algorithm == "Discrete Fourier Transform (DFT)"
            ):

                st.divider()

                st.subheader("Frequency Spectrum")

                st.write(
                    "Magnitude spectrum showing the frequency "
                    "components of the original image."
                )

                st.image(
                    st.session_state.dft_spectrum,
                    caption="DFT Magnitude Spectrum",
                    use_container_width=True
                )
            # Display DCT Coefficients
            if (
                "dct_coefficients" in st.session_state
                and algorithm == "Discrete Cosine Transform (DCT)"
            ):

                st.divider()

                st.subheader("DCT Coefficient Visualization")

                st.write(
                    "Visualization of the frequency coefficients "
                    "obtained from the Discrete Cosine Transform."
                )
                st.write(
                    "DCT Coefficient Statistics:",
                    st.session_state.dct_statistics
                )

                st.image(
                    st.session_state.dct_coefficients,
                    caption="DCT Coefficients",
                    use_container_width=True
                )
            
            # --------------------------------------------------
            # DWT Coefficient Visualization
            # --------------------------------------------------

            if (
                "dwt_LL" in st.session_state
                and algorithm == "Discrete Wavelet Transform (DWT)"
            ):

                st.divider()

                st.subheader("DWT Coefficient Visualization")

                st.write(
                    "The Haar Wavelet Transform decomposes "
                    "the image into four frequency components."
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        normalize_dwt_coefficients(
                            st.session_state.dwt_LL
                        ),
                        caption="LL - Approximation Coefficients",
                        use_container_width=True
                    )

                    st.image(
                        normalize_dwt_coefficients(
                            st.session_state.dwt_LH
                        ),
                        caption="LH - Horizontal Detail",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        normalize_dwt_coefficients(
                            st.session_state.dwt_HL
                        ),
                        caption="HL - Vertical Detail",
                        use_container_width=True
                    )

                    st.image(
                        normalize_dwt_coefficients(
                            st.session_state.dwt_HH
                        ),
                        caption="HH - Diagonal Detail",
                        use_container_width=True
                    )
            # --------------------------------------------------
            # WHT Coefficient Visualization
            # --------------------------------------------------
    
            if (
                "wht_coefficients" in st.session_state
                and algorithm == "Walsh-Hadamard Transform (WHT)"
            ):
    
                st.divider()
    
                st.subheader("WHT Coefficient Visualization")
    
                st.write(
                    "The following image represents the "
                    "Walsh-Hadamard transform coefficients."
                )
    
                st.image(
                    st.session_state.wht_coefficients,
                    caption="WHT Coefficients",
                    width=400
                )    
    # --------------------------------------------------
    # Sequential Processing
    # --------------------------------------------------
        
   
  
    elif experiment_mode == "Sequential Processing":
    
        st.subheader("Sequential Processing")
    
        st.write(
            "Apply multiple image processing algorithms "
            "sequentially to the uploaded image."
        )
    
        st.divider()
    
        # Select Sequential Algorithms
        st.markdown("### Select Processing Stages")
        st.write(
            "Select the algorithms you want to apply "
            "and arrange them in the desired execution order."
        )

        selected_stages = st.multiselect(
            "Choose Processing Algorithms:",
            [
                "Gaussian Noise",
                "Mean Filter",
                "Median Filter",
                "Gaussian Filter",
                "Histogram Equalization",
                "CLAHE"
            ],
            default=[
                "Gaussian Noise"
            ],
            key="sequential_selected_stages"
        )
        
        if not selected_stages:
            st.info("Please select at least one processing algorithm.")
        else:
            st.markdown("### Selected Processing Order")
        
            for index, stage in enumerate(selected_stages, start=1):
                st.write(f"Stage {index}: {stage}")
            
        st.divider()

        st.markdown("### Configure Algorithm Parameters")
        
        sequential_parameters = {}
        
        for stage in selected_stages:
        
            st.markdown(f"#### {stage}")
        
            if stage == "Gaussian Noise":
        
                sequential_parameters[stage] = st.slider(
                    "Noise Standard Deviation (Sigma)",
                    min_value=5,
                    max_value=75,
                    value=25,
                    step=5,
                    key="dynamic_sequential_noise_sigma"
                )
        
            elif stage == "Mean Filter":
        
                sequential_parameters[stage] = st.select_slider(
                    "Mean Filter Kernel Size",
                    options=[3, 5, 7, 9, 11],
                    value=3,
                    key="dynamic_sequential_mean_kernel"
                )
        
            elif stage == "Median Filter":
        
                sequential_parameters[stage] = st.select_slider(
                    "Median Filter Kernel Size",
                    options=[3, 5, 7, 9, 11],
                    value=3,
                    key="dynamic_sequential_median_kernel"
                )
        
            elif stage == "Gaussian Filter":
        
                gaussian_kernel = st.select_slider(
                    "Gaussian Filter Kernel Size",
                    options=[3, 5, 7, 9, 11],
                    value=3,
                    key="dynamic_sequential_gaussian_kernel"
                )
        
                gaussian_sigma = st.slider(
                    "Gaussian Filter Sigma",
                    min_value=0.1,
                    max_value=5.0,
                    value=1.0,
                    step=0.1,
                    key="dynamic_sequential_gaussian_sigma"
                )
        
                sequential_parameters[stage] = {
                    "kernel_size": gaussian_kernel,
                    "sigma": gaussian_sigma
                }
        
            elif stage == "CLAHE":
        
                clip_limit = st.slider(
                    "CLAHE Clip Limit",
                    min_value=1.0,
                    max_value=5.0,
                    value=2.0,
                    step=0.5,
                    key="dynamic_sequential_clahe_clip"
                )
        
                tile_size = st.select_slider(
                    "CLAHE Tile Grid Size",
                    options=[4, 6, 8, 10, 12],
                    value=8,
                    key="dynamic_sequential_clahe_tile"
                )
        
                sequential_parameters[stage] = {
                    "clip_limit": clip_limit,
                    "tile_grid_size": tile_size
                }
    
        ##st.divider()
    
        st.divider()

        if st.button(
            "Run Sequential Experiment",
            disabled=not selected_stages
        ):

            current_image = original_image

            stage_results = []

            total_start = time.perf_counter()

            for stage in selected_stages:

                stage_start = time.perf_counter()

                # Gaussian Noise
                if stage == "Gaussian Noise":

                    current_image = add_gaussian_noise(
                        current_image,
                        mean=0.0,
                        sigma=float(sequential_parameters[stage])
                    )

                # Mean Filter
                elif stage == "Mean Filter":

                    current_image = apply_mean_filter(
                        current_image,
                        kernel_size=sequential_parameters[stage]
                    )

                # Median Filter
                elif stage == "Median Filter":

                    current_image = apply_median_filter(
                        current_image,
                        kernel_size=sequential_parameters[stage]
                    )

                # Gaussian Filter
                elif stage == "Gaussian Filter":

                    current_image = apply_gaussian_filter(
                        current_image,
                        kernel_size=sequential_parameters[stage]["kernel_size"],
                        sigma=sequential_parameters[stage]["sigma"]
                    )

                # Histogram Equalization
                elif stage == "Histogram Equalization":

                    current_image = apply_histogram_equalization(
                        current_image
                    )

                # CLAHE
                elif stage == "CLAHE":

                    current_image = apply_clahe(
                        current_image,
                        clip_limit=sequential_parameters[stage]["clip_limit"],
                        tile_grid_size=sequential_parameters[stage]["tile_grid_size"]
                    )

                stage_time = (
                    time.perf_counter() - stage_start
                ) * 1000

                stage_results.append({
                    "algorithm": stage,
                    "image": current_image.copy(),
                    "processing_time": stage_time
                })

            total_time = (
                time.perf_counter() - total_start
            ) * 1000

            # Save sequential results
            st.session_state.sequential_stage_results = stage_results

            st.session_state.sequential_final_image = current_image

            st.session_state.sequential_total_time = total_time

            st.success(
                "Sequential processing completed successfully."
            )

        # Display Sequential Results
        if "sequential_stage_results" in st.session_state:

            st.divider()

            st.subheader("Sequential Processing Results")

            st.metric(
                "Total Processing Time (ms)",
                f"{st.session_state.sequential_total_time:.3f}"
            )

            result_columns = st.columns(3)

            with result_columns[0]:
                st.image(
                    original_image,
                    caption="Original Image",
                    use_container_width=True
                )

            for index, result in enumerate(
                st.session_state.sequential_stage_results
            ):

                with result_columns[(index + 1) % 3]:

                    st.image(
                        result["image"],
                        caption=f'Stage {index + 1}: {result["algorithm"]}',
                        use_container_width=True
                    )

                    st.caption(
                        f'Processing Time: {result["processing_time"]:.3f} ms'
                    )

        

    # --------------------------------------------------
    # Multiple / Parallel Processing
    # --------------------------------------------------

    elif experiment_mode == "Multiple / Parallel Processing":
        st.subheader("Multiple / Parallel Processing")
        st.write(
            "Select multiple algorithms to process "
            "the original image independently."
        )

        st.divider()
    
        selected_algorithms = st.multiselect(
            "Select Processing Algorithms:",
            [
                "Gaussian Noise",
                "Mean Filter",
                "Median Filter",
                "Gaussian Filter",
                "Histogram Equalization",
                "CLAHE"
            ],
            default=["Gaussian Noise"],
            key="multiple_algorithms_v2"
        )
    
        sigma = 25
        kernel_size = 3
        if "Gaussian Noise" in selected_algorithms:
            sigma = st.slider(
                "Gaussian Noise Sigma",
                min_value=5,
                max_value=75,
                value=25,
                step=5,
                key="multiple_sigma"
            )
        if "Mean Filter" in selected_algorithms:
            kernel_size = st.select_slider(
                "Mean Filter Kernel Size",
                options=[3, 5, 7, 9, 11],
                value=3,
                key="multiple_kernel"
            )
     
    
        if "Median Filter" in selected_algorithms:
            median_kernel_size = st.select_slider(
                "Median Filter Kernel Size",
                options=[3, 5, 7, 9, 11],
                value=3,
                key="multiple_median_kernel"
            )
        
        gaussian_kernel_size = 3
        gaussian_sigma = 1.0
    
        if "Gaussian Filter" in selected_algorithms:
    
            st.markdown("### Gaussian Filter Parameters")
    
            gaussian_kernel_size = st.select_slider(
                "Gaussian Filter Kernel Size",
                options=[3, 5, 7, 9, 11],
                value=3,
                key="multiple_gaussian_kernel"
            )
    
            gaussian_sigma = st.slider(
                "Gaussian Filter Sigma",
                min_value=0.1,
                max_value=5.0,
                value=1.0,
                step=0.1,
                key="multiple_gaussian_sigma"
            )   
        # CLAHE Parameters
        if "CLAHE" in selected_algorithms:

            st.markdown("### CLAHE Parameters")

            clahe_clip_limit = st.slider(
                "CLAHE Clip Limit",
                min_value=1.0,
                max_value=5.0,
                value=2.0,
                step=0.5,
                key="multiple_clahe_clip"
            )

            clahe_tile_size = st.select_slider(
                "CLAHE Tile Grid Size",
                options=[4, 6, 8, 10, 12],
                value=8,
                key="multiple_clahe_tile"
            )  
    
        st.divider()
    
        if st.button("Run Multiple Processing"):
            if not selected_algorithms:
                st.warning(
                    "Please select at least one processing algorithm."
                )
            else:
    
                results = {}
                processing_times = {}
            
                for algorithm in selected_algorithms:
            
                    start_time = time.perf_counter()
            
                    if algorithm == "Gaussian Noise":
            
                        results[algorithm] = add_gaussian_noise(
                            original_image,
                            mean=0.0,
                            sigma=float(sigma)
                        )
            
                    elif algorithm == "Mean Filter":
            
                        results[algorithm] = apply_mean_filter(
                            original_image.convert("RGB"),
                            kernel_size=kernel_size
                        )
                    elif algorithm == "Median Filter":
        
                        results[algorithm] = apply_median_filter(
                            original_image.convert("RGB"),
                            kernel_size=median_kernel_size
                        ) 
                    elif algorithm == "Gaussian Filter":
                        results[algorithm] = apply_gaussian_filter(
                            original_image.convert("RGB"),
                            kernel_size=gaussian_kernel_size,
                            sigma=gaussian_sigma
                        )
                    
                    # Histogram Equalization
                    elif algorithm == "Histogram Equalization":

                        results[algorithm] = apply_histogram_equalization(
                            original_image
                        )

                    # CLAHE
                    elif algorithm == "CLAHE":

                        results[algorithm] = apply_clahe(
                            original_image,
                            clip_limit=clahe_clip_limit,
                            tile_grid_size=clahe_tile_size
                        )    
                    processing_times[algorithm] = (
                        time.perf_counter() - start_time
                    ) * 1000
            
                st.session_state.multiple_results = results
            
                st.session_state.multiple_processing_times = (
                    processing_times
                )
            
                st.success(
                    "Multiple processing completed successfully."
                )
       
        if "multiple_results" in st.session_state:
    
            results = st.session_state.multiple_results
    
            if results:
    
                st.divider()
                st.subheader("Processing Results")
    
                original_rgb = original_image.convert("RGB")
    
                columns = st.columns(len(results) + 1)
    
                with columns[0]:
                    st.image(
                        original_rgb,
                        caption="Original Image",
                        use_container_width=True
                    )
    
                for index, (algorithm, result) in enumerate(results.items()):
    
                    with columns[index + 1]:
                        st.image(
                            result,
                            caption=algorithm,
                            use_container_width=True
                        )
    
                    
            else:
                st.warning("Please select at least one algorithm.")
    

    # --------------------------------------------------
    # Back to Dashboard
    # --------------------------------------------------

    st.divider()

    if st.button("Back to Dashboard"):

        st.session_state.current_page = "Dashboard"
        st.rerun()

# --------------------------------------------------
# Results & Evaluation Page
# --------------------------------------------------

def results_page():

    st.title("Results & Evaluation")

    st.write(
        "Review processed images and compare "
        "their quantitative quality measurements."
    )

    st.divider()

    # Check uploaded image
    if "uploaded_image" not in st.session_state:

        st.warning(
            "Please upload an image and run an experiment first."
        )
        return

    original_image = st.session_state.uploaded_image.convert("RGB")

    # Collect available processing results
    processed_results = []

    # 1. Single Algorithm Result
    if "experiment_result" in st.session_state:

        processed_results.append((
            st.session_state.get(
                "experiment_name",
                "Single Algorithm Result"
            ),
            st.session_state.experiment_result
        ))

    
    # 2. Sequential Processing Results
    if "sequential_stage_results" in st.session_state:

        for stage_result in st.session_state.sequential_stage_results:

            processed_results.append((
                "Sequential: " + stage_result["algorithm"],
                stage_result["image"]
            ))

    # 3. Multiple Processing Results
    if "multiple_results" in st.session_state:

        for algorithm, result in st.session_state.multiple_results.items():

            processed_results.append((
                "Multiple: " + algorithm,
                result
            ))

    # Check whether results exist
    if not processed_results:

        st.info(
            "No experiment results are available yet. "
            "Please run an experiment first."
        )
        return

    # --------------------------------------------------
    # Section 1&2: Original and Processed Images
    # --------------------------------------------------

    st.subheader("Original and Processed Images")
    display_results = [
        ("Original Image", original_image)
    ] + processed_results

    for index in range(0, len(display_results), 2):
        columns = st.columns(2)
        for offset in range(2):
            result_index = index + offset
            if result_index >= len(display_results):
                break
            algorithm, result = display_results[result_index]
            with columns[offset]:
                st.image(
                    result,
                    caption=algorithm,
                    width=250
                )

    st.divider()

    # --------------------------------------------------
    # Section 3: Image Quality Evaluation
    # --------------------------------------------------

    st.subheader("Image Quality Evaluation")

    evaluation_data = []

    for algorithm, result in processed_results:
    
        st.write("Algorithm:", algorithm)
        mse = calculate_mse(original_image, result)
        psnr = calculate_psnr(original_image, result)
        ssim = calculate_ssim(original_image, result)
        contrast = calculate_contrast(result)
        entropy = calculate_entropy(result)
        
        # Identify Algorithm Category
        if "Gaussian Noise" in algorithm:
            category = "Noise Model"
        
        elif any(name in algorithm for name in [
            "Mean Filter",
            "Median Filter",
            "Gaussian Filter"
        ]):
            category = "Image Denoising"
        
        elif any(name in algorithm for name in [
            "Histogram Equalization",
            "CLAHE"
        ]):
            category = "Image Enhancement"
        
        elif any(name in algorithm for name in [
            "DFT",
            "DCT",
            "DWT",
            "WHT"
        ]):
            category = "Transform Methods"
        
        else:
            category = "Other"
            
        processing_time = None
    
        if algorithm == st.session_state.get("experiment_name"):
            processing_time = st.session_state.get(
                "experiment_processing_time"
            )
    
        
        elif algorithm.startswith("Sequential: "):

            stage_name = algorithm.replace("Sequential: ", "")

            for stage_result in st.session_state.get(
                "sequential_stage_results", []
            ):
                if stage_result["algorithm"] == stage_name:
                    processing_time = stage_result["processing_time"]
                    break

    
        elif algorithm.startswith("Multiple: "):
            original_algorithm = algorithm.replace("Multiple: ", "")
    
            processing_time = st.session_state.get(
                "multiple_processing_times", {}
            ).get(original_algorithm)
    
        evaluation_data.append({
            "Algorithm": algorithm,
            "Category": category,
            "MSE": round(float(mse), 4),
            "PSNR (dB)": round(float(psnr), 4),
            "SSIM": round(float(ssim), 4),
            "Global Contrast": round(float(contrast), 4),
            "Image Entropy": round(float(entropy), 4),
            "Processing Time (ms)": (
                round(float(processing_time), 3)
                if processing_time is not None
                else None
            )
        })
    # Display comparison table
    st.markdown("### Performance Comparison Table")

    results_df = pd.DataFrame(evaluation_data)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # Download Experimental Results
    # --------------------------------------------------

    st.markdown("### Download Experimental Results")

    csv_results = results_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Download Results as CSV",
        data=csv_results,
        file_name="image_processing_results.csv",
        mime="text/csv"
    )

    
    st.divider()

    # --------------------------------------------------
    # Section 4: Comparison Charts
    # --------------------------------------------------

    st.subheader("Visual Comparison")

    chart_data = results_df.set_index("Algorithm")

    st.markdown("### Mean Squared Error (MSE)")

    #st.bar_chart(chart_data["MSE"])
    
    fig_mse = px.bar(
        chart_data.reset_index(),
        x="Algorithm",
        y="MSE",
        title="Mean Squared Error (MSE)"
    )
    
    fig_mse.update_traces(width=0.35)
    fig_mse.update_layout(
        height=400,
        bargap=0.6
    )

    st.plotly_chart(fig_mse, use_container_width=True)

    st.markdown("### Peak Signal-to-Noise Ratio (PSNR)")

    #st.bar_chart(chart_data["PSNR (dB)"])
    # Prepare PSNR chart data
    psnr_chart_data = chart_data.reset_index().copy()
    
    # Exclude infinite values from the chart only
    psnr_chart_data["PSNR (dB)"] = psnr_chart_data[
        "PSNR (dB)"
    ].replace([np.inf, -np.inf], np.nan)
    
    fig_psnr = px.bar(
        psnr_chart_data,
        x="Algorithm",
        y="PSNR (dB)",
        title="Peak Signal-to-Noise Ratio (PSNR)"
    )
   
    fig_psnr.update_traces(width=0.35)
    fig_psnr.update_layout(
        height=400,
        bargap=0.6
    )
    st.plotly_chart(fig_psnr, use_container_width=True)

    st.markdown("### Structural Similarity Index (SSIM)")

    #st.bar_chart(chart_data["SSIM"])
  
    fig_ssim = px.bar(
        chart_data.reset_index(),
        x="Algorithm",
        y="SSIM",
        title="Structural Similarity Index (SSIM)"
    )
    fig_ssim.update_traces(width=0.35)
    fig_ssim.update_layout(
        height=400,
        bargap=0.6
    )
    st.plotly_chart(fig_ssim, use_container_width=True)
    # -----------------------------------------
    # Global Contrast Comparison
    # -----------------------------------------

    st.markdown("### Global Contrast Comparison")

    fig_contrast = px.bar(
        chart_data.reset_index(),
        x="Algorithm",
        y="Global Contrast",
        title="Global Contrast Comparison"
    )

    fig_contrast.update_traces(width=0.35)

    fig_contrast.update_layout(
        height=400,
        bargap=0.6
    )

    st.plotly_chart(
        fig_contrast,
        use_container_width=True
    )
    
    # -----------------------------------------
    # Image Entropy Comparison
    # -----------------------------------------

    st.markdown("### Image Entropy Comparison")

    fig_entropy = px.bar(
        chart_data.reset_index(),
        x="Algorithm",
        y="Image Entropy",
        title="Image Entropy Comparison"
    )

    fig_entropy.update_traces(width=0.35)

    fig_entropy.update_layout(
        height=400,
        bargap=0.6
    )

    st.plotly_chart(
        fig_entropy,
        use_container_width=True
    )

    # -----------------------------------------
    # Processing Time Comparison
    # -----------------------------------------

    st.markdown("### Processing Time Comparison")

    fig_time = px.bar(
        chart_data.reset_index(),
        x="Algorithm",
        y="Processing Time (ms)",
        title="Algorithm Processing Time (ms)"
    )

    fig_time.update_traces(width=0.35)

    fig_time.update_layout(
        height=400,
        bargap=0.6
    )

    st.plotly_chart(fig_time, use_container_width=True)
    
    # --------------------------------------------------
    # Section 5: Histogram Visualization
    # --------------------------------------------------

    st.subheader("Image Histogram Comparison")

    selected_result_name = st.selectbox(
        "Select an Image for Histogram Comparison:",
        results_df["Algorithm"].tolist(),
        key="histogram_selected_result"
    )
    
    histogram_type = st.radio(
        "Select Histogram Type:",
        ["Grayscale Histogram", "RGB Histogram"],
        horizontal=True,
        key="histogram_type"
    )

    selected_result = next(
        result
        for algorithm, result in processed_results
        if algorithm == selected_result_name
    )

    if histogram_type == "Grayscale Histogram":

        original_gray = np.array(
            original_image.convert("L")
        )

        processed_gray = np.array(
            selected_result.convert("L")
        )

        fig_histogram = px.histogram(
            title="Grayscale Histogram Comparison"
        )

        fig_histogram.add_histogram(
            x=original_gray.flatten(),
            name="Original Image",
            opacity=0.6,
            nbinsx=256
        )

        fig_histogram.add_histogram(
            x=processed_gray.flatten(),
            name="Processed Image",
            opacity=0.6,
            nbinsx=256
        )

    else:

        original_rgb = np.array(
            original_image.convert("RGB")
        )

        processed_rgb = np.array(
            selected_result.convert("RGB")
        )

        fig_histogram = px.histogram(
            title="RGB Histogram Comparison"
        )

        for channel, color in enumerate(["Red", "Green", "Blue"]):

            fig_histogram.add_histogram(
                x=original_rgb[:, :, channel].flatten(),
                name=f"Original {color}",
                opacity=0.35,
                nbinsx=256
            )

            fig_histogram.add_histogram(
                x=processed_rgb[:, :, channel].flatten(),
                name=f"Processed {color}",
                opacity=0.35,
                nbinsx=256
            )

    fig_histogram.update_layout(
        barmode="overlay",
        height=450,
        xaxis_title="Pixel Intensity (0–255)",
        yaxis_title="Pixel Frequency"
    )

    st.plotly_chart(
        fig_histogram,
        use_container_width=True
    )
    
    # --------------------------------------------------
    # Section 6: Image Statistical Analysis
    # --------------------------------------------------

    st.subheader("Image Statistical Analysis")

    # Calculate Original Image Statistics
    original_statistics = calculate_image_statistics(
        original_image
    )

    statistics_data = []

    statistics_data.append({
        "Image": "Original Image",
        **{
            key: round(float(value), 4)
            for key, value in original_statistics.items()
        }
    })

    # Calculate Processed Image Statistics
    for algorithm, result in processed_results:

        processed_statistics = calculate_image_statistics(
            result
        )

        statistics_data.append({
            "Image": algorithm,
            **{
                key: round(float(value), 4)
                for key, value in processed_statistics.items()
            }
        })

    statistics_df = pd.DataFrame(statistics_data)
    # --------------------------------------------------
    # Download Experimental Results as Excel
    # --------------------------------------------------

    excel_buffer = BytesIO()

    
    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:

        results_df.to_excel(
            writer,
            sheet_name="Quality Evaluation",
            index=False
        )

        statistics_df.to_excel(
            writer,
            sheet_name="Image Statistics",
            index=False
        )

        # Format Excel Worksheets
        from openpyxl.styles import (
            Font, PatternFill, Alignment,
            Border, Side
        )

        for worksheet in writer.sheets.values():

            # Format Header Row
            for cell in worksheet[1]:

                cell.font = Font(
                    bold=True,
                    color="FFFFFF",
                    size=11
                )

                cell.fill = PatternFill(
                    start_color="1F4E78",
                    end_color="1F4E78",
                    fill_type="solid"
                )

                cell.alignment = Alignment(
                    horizontal="center",
                    vertical="center"
                )

            # Adjust Column Width
            for column_cells in worksheet.columns:

                max_length = 0
                column_letter = column_cells[0].column_letter

                for cell in column_cells:
                    if cell.value is not None:
                        max_length = max(
                            max_length,
                            len(str(cell.value))
                        )

                worksheet.column_dimensions[
                    column_letter
                ].width = max_length + 4

            # Freeze Header Row
            worksheet.freeze_panes = "A2"

            # Enable Auto Filter
            worksheet.auto_filter.ref = worksheet.dimensions

            # Add Cell Borders
            thin_border = Border(
                left=Side(style="thin", color="D9E2F3"),
                right=Side(style="thin", color="D9E2F3"),
                top=Side(style="thin", color="D9E2F3"),
                bottom=Side(style="thin", color="D9E2F3")
            )

            for row in worksheet.iter_rows():
                for cell in row:

                    cell.border = thin_border

                    if cell.row > 1:
                        cell.alignment = Alignment(
                            horizontal="center",
                            vertical="center"
                        )


    
    excel_data = excel_buffer.getvalue()

    st.download_button(
        label="Download Results as Excel",
        data=excel_data,
        file_name="image_processing_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


    st.markdown("### Statistical Comparison Table")

    st.dataframe(
        statistics_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # Statistical Comparison Line Chart
    # --------------------------------------------------

    st.markdown("### Statistical Comparison")

    statistical_metrics = [
        "Mean Intensity",
        "Standard Deviation",
        "Minimum Intensity",
        "Maximum Intensity",
        "Median Intensity"
    ]

    fig_statistics = px.line(
        statistics_df,
        x="Image",
        y=statistical_metrics,
        markers=True,
        title="Image Statistical Measures Comparison"
    )

    fig_statistics.update_layout(
        height=500,
        xaxis_title="Image",
        yaxis_title="Intensity Value",
        legend_title="Statistical Measures",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_statistics,
        use_container_width=True
    )

    st.divider()

    # Back to Dashboard
    if st.button("Back to Dashboard"):

        st.session_state.current_page = "Dashboard"
        st.rerun()
# --------------------------------------------------
# 8. Protected application
# --------------------------------------------------


def main_application():

    # Main Dashboard Header
   # st.title("Cloud Image Processing as a Service")
    #st.title("Cloud Image Processing as a Service")

    st.caption(
        "A Cloud-Based Platform for Experimental Digital Image Processing"
    )

    st.write(
        "Welcome to the Cloud Image Processing Platform."
    )

    st.write(
        "A cloud-based environment for experimental "
        "digital image processing."
    )

    st.divider()

    # User Information
    st.subheader("User Workspace")

    st.success(
        f"Welcome, {st.session_state.user.email}"
    )

    st.divider()

    # Dashboard Modules
    st.subheader("Platform Modules")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 🖼️ Image Upload")

        st.write(
            "Upload and manage digital images."
        )

        if st.button(
            "Open Image Upload",
            use_container_width=True
        ):
            st.session_state.current_page = "Image Upload"
            st.rerun()

        st.markdown("### 🧰 Algorithm Library")

        st.write(
            "Explore the available image processing algorithms."
        )

        if st.button(
            "Open Algorithm Library",
            use_container_width=True
        ):
            st.session_state.current_page = "Algorithm Library"
            st.rerun()
        

    with col2:

        st.markdown("### 🧪 Experiments")

        st.write(
            "Configure and execute image processing experiments."
        )


        if st.button(
            "Open Experiments",
            use_container_width=True
        ):
            st.session_state.current_page = "Experiments"
            st.rerun()
        
        st.markdown("### 📊 Results & Evaluation")

        st.write(
            "View processed images and quantitative results."
        )

        if st.button(
            "View Results",
            use_container_width=True
        ):
            st.session_state.current_page = "Results & Evaluation"
            st.rerun()
        
    st.divider()
    #----------------
    if st.session_state.current_page == "Image Upload":

        image_upload_page()

        if st.button("Back to Dashboard"):
            st.session_state.current_page = "Dashboard"
            st.rerun()
    #---------------
    elif st.session_state.current_page == "Algorithm Library":

        algorithm_library_page()
    #---------------
    elif st.session_state.current_page == "Experiments":
        experiments_page()
    elif st.session_state.current_page == "Results & Evaluation":
        results_page()
    #---------------
    # Logout
    if st.button("Logout"):

        try:
            supabase.auth.sign_out()

        finally:
            st.session_state.user = None
            st.session_state.auth_page = "Login"
            st.rerun()
#------------
# Image upload

def image_upload_page():

    st.header("Image Upload")

    st.write(
        "Upload a digital image to begin "
        "your image processing experiments."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=False
    )

    
    if uploaded_file is not None:

        # Read uploaded file content
        uploaded_file_bytes = uploaded_file.getvalue()

        # Check whether this is a new image
        if uploaded_file_bytes != st.session_state.get(
            "uploaded_image_bytes"
        ):

            # Clear previous experiment results
            old_result_keys = [
                "experiment_result",
                "experiment_name",
                "experiment_processing_time",

                "sequential_stage_results",
                "sequential_final_image",
                "sequential_total_time",

                "sequential_noisy_image",
                "sequential_filtered_image",
                "sequential_median_image",
                "sequential_gaussian_image",

                "sequential_noise_time",
                "sequential_filter_time",
                "sequential_median_time",
                "sequential_gaussian_time",

                "multiple_results",
                "multiple_processing_times"
            ]

            for key in old_result_keys:
                st.session_state.pop(key, None)

            # Store the new image identifier
            st.session_state.uploaded_image_bytes = uploaded_file_bytes

        image = Image.open(uploaded_file)


        image_array = np.array(image)

        st.subheader("Original Image")

        st.image(
            image,
            caption="Uploaded Image",
            width=350
        )
        

        st.subheader("Image Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**File Name:**", uploaded_file.name)
            st.write("**Image Format:**", image.format)

        with col2:
            st.write("**Image Width:**", image.width)
            st.write("**Image Height:**", image.height)

        st.write("**Image Mode:**", image.mode)

        st.write(
            "**Array Shape:**",
            image_array.shape
        )

        st.write(
            "**Array Data Type:**",
            image_array.dtype
        )

        st.session_state.uploaded_image = image.copy()
        st.session_state.original_file_size = len(
            uploaded_file_bytes
        )

        st.session_state.image_array = image_array

        st.success(
            "Image uploaded and converted successfully."
        )

#------------

# --------------------------------------------------
# Algorithm Library Page
# --------------------------------------------------
def algorithm_library_page():

    st.header("Algorithm Library")

    st.write(
        "Explore digital image processing algorithms "
        "available in the platform."
    )

    st.divider()

    st.subheader("Available Algorithm Categories")

    col1, col2 = st.columns(2)

    with col1:

        # 1. Image Denoising        
        with st.expander("1. Image Denoising", expanded=True):

            st.write(
                "Noise removal and image restoration."
            )

            st.divider()

            st.markdown("#### Mean Filter")
            st.write(
                "A spatial filtering technique that replaces "
                "each pixel with the average value of its neighborhood."
            )
            st.success("Available")

            st.markdown("#### Median Filter")
            st.write(
                "A nonlinear filtering technique that replaces "
                "each pixel with the median value of its neighborhood."
            )
            st.success("Available")

            st.markdown("#### Gaussian Filter")
            st.write(
                "A smoothing filter that uses a Gaussian-weighted "
                "kernel to reduce image noise."
            )
            st.success("Available")

            st.divider()

            st.markdown("#### Gaussian Noise")
            st.write(
                "A statistical noise model used to simulate "
                "noise corruption in digital images."
            )
            st.info("Available - Noise Model")

            st.divider()

            st.markdown("**Planned Algorithms**")
            st.caption("Wiener Filter, Wavelet Denoising")


        # 2. Image Enhancement
        with st.expander("2. Image Enhancement", expanded=True):

            st.write(
                "Improve image contrast, brightness, "
                "and visual quality."
            )

            st.divider()

            st.markdown("#### Histogram Equalization")
            st.write(
                "A global contrast enhancement technique "
                "that redistributes image intensity values "
                "using histogram equalization."
            )
            st.success("Available")

            st.divider()

            st.markdown("#### CLAHE")
            st.write(
                "Contrast Limited Adaptive Histogram Equalization "
                "enhances local contrast while limiting noise "
                "amplification."
            )
            st.success("Available")

            st.divider()

            st.markdown("**Planned Algorithms**")
            st.caption("Gamma Correction")

        # 3. Edge Detection
        with st.expander("3. Edge Detection"):

            st.write(
                "Identify boundaries and image structures."
            )

            st.caption(
                "Planned: Sobel, Prewitt, Canny, Laplacian"
            )

        # 4. Image Segmentation
        with st.expander("4. Image Segmentation"):

            st.write(
                "Partition images into meaningful regions."
            )

            st.caption(
                "Planned: Thresholding, Otsu, K-means"
            )

    with col2:

        # 5. Morphological Operations
        with st.expander("5. Morphological Operations"):

            st.write(
                "Analyze and process image shapes."
            )

            st.caption(
                "Planned: Erosion, Dilation, "
                "Opening, Closing"
            )

        # 6. Transform Methods
        with st.expander("6. Transform Methods", expanded=True):
        
            st.write(
                "Frequency-domain and mathematical transforms."
            )
        
            st.divider()
        
            # Discrete Fourier Transform
            st.markdown("#### Discrete Fourier Transform (DFT)")
        
            st.write(
                "Transforms an image from the spatial domain "
                "to the frequency domain, allowing analysis "
                "of its frequency components."
            )
        
            st.success("Available")
        
            st.divider()
        
            # Discrete Cosine Transform
            st.markdown("#### Discrete Cosine Transform (DCT)")
        
            st.write(
                "Transforms an image into cosine frequency "
                "coefficients for frequency-domain analysis."
            )
        
            st.success("Available")
        
            st.divider()
        
            # Discrete Wavelet Transform
            st.markdown("#### Discrete Wavelet Transform (DWT)")
        
            st.write(
                "Decomposes an image into approximation "
                "and detail components using wavelet analysis."
            )
        
            st.success("Available")
        
            st.divider()
        
            # Walsh-Hadamard Transform
            st.markdown("#### Walsh-Hadamard Transform (WHT)")

            st.write(
                "Transforms an image into Walsh-Hadamard "
                "coefficients for frequency-domain analysis."
            )

            st.success("Available")

            st.divider()

            st.markdown("**Planned Algorithms**")

            st.caption(
                "No additional algorithms currently planned."
            )
            
        # 7. Image Compression
        with st.expander("7. Image Compression", expanded=True):
        
            st.write(
                "Reduce image storage requirements "
                "while evaluating image quality."
            )
        
            st.divider()
        
            st.markdown("#### JPEG Compression")
        
            st.write(
                "A lossy image compression technique that reduces "
                "file size by encoding image information using "
                "the JPEG format. Compression quality can be "
                "controlled to study the trade-off between "
                "file size and reconstructed image quality."
            )
        
            st.warning("In Development")
        
            st.divider()
        
            st.markdown("#### PNG Compression")

            st.write(
                "A lossless image compression technique that "
                "reduces file size without losing image information. "
                "The compression level can be adjusted to study "
                "its effect on file size and processing time."
            )
            
            st.warning("In Development")
            
            st.divider()
            
            st.markdown("#### Wavelet-Based Compression")

            st.write(
                "A transform-based image compression technique "
                "that uses wavelet decomposition and coefficient "
                "thresholding to reduce image data while controlling "
                "the trade-off between compression and image quality."
            )
            
            st.warning("In Development")
            
            st.divider()
            
            st.markdown("**Planned Algorithms**")
            
            st.caption(
                "SVD Compression"
            )
        
    st.divider()

    st.subheader("Algorithm Availability")

    st.success("Available: Implemented and tested algorithms.")

    st.warning("In Development: Algorithms currently being developed.")

    st.info("Planned: Algorithms intended for future implementation.")

    st.divider()

    if st.button("Back to Dashboard"):
        st.session_state.current_page = "Dashboard"
        st.rerun()


# --------------------------------------------------
# 9. Main application controller
# --------------------------------------------------

handle_auth_callback()

st.title("Cloud Image Processing Platform")
if st.session_state.user is not None:

    if st.session_state.auth_page == "Update Password":
        update_password_page()

    else:
        main_application()

else:

    show_message()

    if st.session_state.auth_page == "Login":
        login_page()

    elif st.session_state.auth_page == "Register":
        register_page()

    elif st.session_state.auth_page == "Forgot Password":
        forgot_password_page()

    elif st.session_state.auth_page == "Update Password":
        update_password_page()
