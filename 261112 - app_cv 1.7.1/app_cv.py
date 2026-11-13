import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import tempfile
import os

# Instalar dependencias necesarias:
# pip install streamlit opencv-python numpy pillow pandas plotly

# --- CONFIGURACIÓN DE PÁGINA Y ESTILOS ---
st.set_page_config(page_title="Computer Vision I - Tecnun", layout="wide", page_icon="Tecnun.png")

st.sidebar.image("Tecnun.png", width=150)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 0.75rem;
            padding-bottom: 0.5rem;
        }
        div[data-testid="stTabs"] {
            margin-top: 0;
        }
        div[data-testid="stTab"] {
            padding-top: 0.25rem;
        }
        div[data-testid="stImage"] {
            margin-top: 0;
        }
        [data-testid="stHorizontalBlock"] {
            align-items: flex-start;
        }
        .stImage > img {
            display: block;
            margin: 0 auto;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📷 Computer Vision I - Tecnun - Interactive Lab")
st.subheader("app_cv (v1.7.1, date 26/10/25)")
st.markdown("""
This application allows you to explore classical computer vision algorithms. 
Upload an image, select a module and a filter from the sidebar, and observe how tuning the parameters affects the result in real-time.
""")

# ==========================================
# FUNCIONES AUXILIARES PARA VISUALIZACIÓN
# ==========================================
def render_2d_histogram(img):
    """Renderiza el histograma 2D (monocanal o RGB)."""
    if len(img.shape) == 2:
        hist_proc, _ = np.histogram(img.ravel(), bins=256, range=(0, 256))
        st.bar_chart(hist_proc, height=180)
    else:
        hist_r, _ = np.histogram(img[:, :, 0].ravel(), bins=256, range=(0, 256))
        hist_g, _ = np.histogram(img[:, :, 1].ravel(), bins=256, range=(0, 256))
        hist_b, _ = np.histogram(img[:, :, 2].ravel(), bins=256, range=(0, 256))

        df_hist = pd.DataFrame({
            'Rojo': hist_r,
            'Verde': hist_g,
            'Azul': hist_b
        })
        st.line_chart(df_hist, color=["#FF0000", "#00FF00", "#0000FF"], height=180)

import plotly.graph_objects as go

def render_3d_color_space(img, max_points=1200, key=None):
    """Renderiza el espacio 3D de forma fluida mediante una sola traza con Graph Objects."""
    if img.max() <= 1:
        img = (img * 255).astype(np.uint8)

    if len(img.shape) == 2:
        img_rgb_3d = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[-1] == 4:
        img_rgb_3d = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    else:
        img_rgb_3d = img

    pixels = img_rgb_3d.reshape(-1, 3)

    # Submuestreo aleatorio
    if len(pixels) > max_points:
        indices = np.random.choice(len(pixels), size=max_points, replace=False)
        pixel_data = pixels[indices]
    else:
        pixel_data = pixels

    # Generar lista de colores Hex
    colors_hex = [f'#{r:02x}{g:02x}{b:02x}' for r, g, b in pixel_data]

    # go.Scatter3d dibuja todos los puntos en 1 sola traza (evita colapsar el navegador)
    fig = go.Figure(data=[
        go.Scatter3d(
            x=pixel_data[:, 0],
            y=pixel_data[:, 1],
            z=pixel_data[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=colors_hex,
                line=dict(width=0.3, color='black')
            )
        )
    ])

    fig.update_layout(
        scene=dict(
            xaxis=dict(title='R', range=[0, 255], backgroundcolor="rgb(220, 220, 220)"),
            yaxis=dict(title='G', range=[0, 255], backgroundcolor="rgb(220, 220, 220)"),
            zaxis=dict(title='B', range=[0, 255], backgroundcolor="rgb(220, 220, 220)"),
            aspectmode='cube'
        ),
        margin=dict(r=0, l=0, b=0, t=0),
        height=280
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


# --- SIDEBAR (CONTROLS) ---
st.sidebar.header("1. Upload an image")
uploaded_file = st.sidebar.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "bmp", "tif"])

if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(uploaded_file.getvalue())
        temp_path = f.name

st.sidebar.header("2. Configure the operation")

operations = {
    "Original": {
        "None (Original)": "none"
    },
    "Module 1: Color Spaces": {
        "None (Original)": "none",
        "Grayscale": "gray",
        "HSV Space": "hsv",
        "________________________________________________": "______",
        "Chromatic coordinates": "chromatic_coordinates",
        "White-Patch": "white_patch",
        "Connected Components": "connected_components",
        "_________________________________________________": "_______",
        "Resize and Interpolation": "resize_interpolation",
    },
     "Module 2: Basic Intensity Transformations": {
        "None (Original)": "none",
        "Negative": "negative",
        "Logarithmic": "log",
        "Power-Law (Gamma)": "gamma",
        "___________________________________________": "_",
        "Automatic Contrast Stretching": "contrast_stretching_auto",
        "Manual Contrast Stretching": "contrast_stretching_manual",
        "____________________________________________": "__",
        "Intensity-Level Slicing (constant background)": "intensity_slicing",
        "Intensity-Level Slicing (preserve background)": "intensity_slicing_preserve",
        "_____________________________________________": "___",
        "Bit-plane slicing visualization": "bit_plane_slicing_visualization",
        "Bit-plane slicing reconstruction": "bit_plane_slicing_reconstruction",
    },   
    "Module 3: Histograms and Thresholding": {
        "None (Original)": "none",
        "Histogram Equalization": "equalize",
        "Adaptative histogram Equalization (CLAHE)": "clahe",
        "______________________________________________": "____",
        "Manual Thresholding": "threshold",
        "Automatic Thresholding (Otsu)": "threshold_auto_otsu",
        "Automatic Thresholding (Zack)": "threshold_auto_zack",
        "Color Thresholding": "threshold_color",
    },
    "Module 4: Low-frequency Filters": {
        "None (Original)": "none",
        "Box (mean) Blur (Smoothing)": "blur_box",
        "Gaussian Blur (Smoothing)": "blur_gaussian",
        "Median Filter": "blur_median",
        "Sharpening (Unsharp Mask)": "sharpening",
    },    
    "Module 5: High-frequency Filters": {
        "None (Original)": "none",
        "Sobel": "sobel",
        "Laplacian": "laplacian",
        "Laplacian of Gaussian (LoG)": "laplacian_of_gaussian",
        "Canny Edge Detector": "canny",
    },
    "Module 6: Transformations": {
        "None (Original)": "none",
        "Hough for lines": "hough",
        "Hough for circles": "hough_circles",
    },
    "Module 7: Morphological Operations": {
        "None (Original)": "none",
        "Erosion": "morph_erode",
        "Dilation": "morph_dilate", 
        "_______________________________________________": "_____",
        "Opening": "morph_open",
        "Closing": "morph_close",
        "________________________________________________": "______",
        "Morphological Standard Gradient": "morph_gradient",
        "Skeletonization": "morph_skeletonization",
        "White Top-hat": "morph_tophat",
    }
}

selected_module = st.sidebar.selectbox("Select Module:", list(operations.keys()))
selected_op_name = st.sidebar.selectbox("Select Filter:", list(operations[selected_module].keys()))

# --- CUSTOM CODE SECTION ---
st.sidebar.header("3. Try your code")
st.sidebar.markdown("Use **`img_in`** as your input variable (RGB format) and store the final result in **`img_out`**.")
default_code = """# Example:
gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)
img_out = cv2.Canny(gray, 100, 200)
"""
text_area_code = st.sidebar.text_area("Paste your OpenCV code here:", value=default_code, height=150)
button_run_code = st.sidebar.button("Run Custom Code")

op = operations[selected_module][selected_op_name]

if op == 'resize_interpolation':
    st.sidebar.markdown("### Resize Parameters")
    new_scale = st.sidebar.slider("New Scale", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    interpolation_methods = {
        "Nearest Neighbor": cv2.INTER_NEAREST,
        "Bilinear": cv2.INTER_LINEAR,
        "Bicubic": cv2.INTER_CUBIC,
        "Area": cv2.INTER_AREA,
        "Lanczos": cv2.INTER_LANCZOS4
    }
    #selected_interpolation_name = st.sidebar.selectbox("Select Interpolation Method:", list(interpolation_methods.keys()))
    #selected_interpolation = interpolation_methods[selected_interpolation_name]

    with st.sidebar.popover("🎛️ Select Interpolation Method"):
        st.markdown("### Interpolation Method")
        selected_interpolation_name = st.radio(
            "Select the algorithm:",
            options=list(interpolation_methods.keys()),
            index=1  # Bilinear por defecto
        )
    # Extraer el flag de OpenCV correspondiente
    selected_interpolation = interpolation_methods[selected_interpolation_name]

if op == 'gamma':
    st.sidebar.markdown("### Gamma Parameter")
    gamma = st.sidebar.slider("Gamma Value", min_value=0.1, max_value=25.0, value=2.0, step=0.1)

if op == 'contrast_stretching_manual':
    st.sidebar.markdown("### Manual Contrast Stretching Parameters")
    r_min = st.sidebar.slider("r_min", min_value=0, max_value=255, value=70, step=1)
    r_max = st.sidebar.slider("r_max", min_value=0, max_value=255, value=180, step=1)
    s_min = st.sidebar.slider("s_min", min_value=0, max_value=255, value=30, step=1)
    s_max = st.sidebar.slider("s_max", min_value=0, max_value=255, value=225, step=1)

if op in ['intensity_slicing', 'intensity_slicing_preserve']:
    st.sidebar.markdown("### Intensity-Level Slicing Parameters")
    threshold_min = st.sidebar.slider("threshold_min", min_value=0, max_value=255, value=0, step=1)
    threshold_max = st.sidebar.slider("threshold_max", min_value=0, max_value=255, value=45, step=1)

if op == 'bit_plane_slicing_visualization':
    st.sidebar.markdown("### Bit Plane Slicing Parameter")
    bit_plane = st.sidebar.slider("Bit Plane (0-7) view", min_value=0, max_value=7, value=7, step=1)

if op == 'bit_plane_slicing_reconstruction':
    st.sidebar.markdown("### Bit Plane Slicing Parameter")
    bit_plane = st.sidebar.slider("Reconstruction from bit plane (0-7) to bit plane 7", min_value=0, max_value=7, value=7, step=1)

if op == 'clahe':
    st.sidebar.markdown("### CLAHE Parameters")
    clip_limit = st.sidebar.slider("Clip Limit", min_value=1, max_value=300, value=2, step=1)
    grid_size = st.sidebar.slider("Grid Size (tileGridSize)", min_value=1, max_value=20, value=8, step=1)

if op == 'threshold':
    st.sidebar.markdown("### Manual Threshold Parameter")
    thresh_val = st.sidebar.slider("Threshold Value", min_value=0, max_value=255, value=127)

if op == 'threshold_color':
    st.sidebar.markdown("### 3D RGB Box Thresholding")
    
    # Valores por defecto extraídos exactamente de la diapositiva
    R_p = st.sidebar.slider("R_p (Red Centroid)", 0.0, 255.0, 117.5, step=0.5)
    G_p = st.sidebar.slider("G_p (Green Centroid)", 0.0, 255.0, 66.0, step=0.5)
    B_p = st.sidebar.slider("B_p (Blue Centroid)", 0.0, 255.0, 38.5, step=0.5)
    s1 = st.sidebar.slider("s1 (Red Width)", 0, 255, 113)
    s2 = st.sidebar.slider("s2 (Green Width)", 0, 255, 80)
    s3 = st.sidebar.slider("s3 (Blue Width)", 0, 255, 77)

if op in ['blur_box', 'blur_gaussian', 'blur_median', 'sharpening', 'laplacian', 'laplacian_of_gaussian', 'sobel', 
          'hough_circles','morph_erode', 'morph_dilate', 'morph_open', 'morph_close', 'morph_gradient', 'morph_skeletonization', 'morph_tophat']:
    st.sidebar.markdown("### Kernel Parameter")
    ksize = st.sidebar.slider("Kernel Size (ksize)", min_value=1, max_value=31, value=3, step=2)

if op in ['blur_gaussian', 'laplacian_of_gaussian', 'canny', 'hough']:
    st.sidebar.markdown("### Gaussian Sigma Parameter")
    sigma = st.sidebar.slider("Sigma Value (sigma)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)

if op == 'sharpening':
    st.sidebar.markdown("### Sharpening Parameters")
    alpha = st.sidebar.slider("Sharpening Strength (alpha)", min_value=0.0, max_value=5.0, value=1.0, step=0.1)

if op == 'laplacian_of_gaussian':
    st.sidebar.markdown("### Laplacian of Gaussian (LoG) Parameters")
    ksize_log = st.sidebar.slider("Laplacian Kernel Size (ksize_log)", min_value=1, max_value=31, value=1, step=2)

if op == 'sobel':
    st.sidebar.markdown("### Sobel Parameter")

    sobel_directions = {
        "X Axis (Vertical Edges)": (1, 0),
        "Y Axis (Horizontal Edges)": (0, 1),
        "Both (Magnitude X + Y)": (1, 1),
    }

    with st.sidebar.popover("🎛️ Select Sobel Direction"):
        st.markdown("### Sobel Direction")
        selected_sobel_dir_name = st.radio(
            "Select direction:",
            options=list(sobel_directions.keys()),
            index=0,  # "X Axis" por defecto
        )

    # Extraer las derivadas dx y dy correspondientes
    dx, dy = sobel_directions[selected_sobel_dir_name]

if op in ['canny', 'hough']:
    st.sidebar.markdown("### Canny Parameters")
    min = st.sidebar.slider("Minimum Threshold (min)", min_value=0, max_value=255, value=50)
    max = st.sidebar.slider("Maximum Threshold (max)", min_value=0, max_value=255, value=150)

if op == 'hough':
    st.sidebar.markdown("### Hough Transform Parameters")
    rho = st.sidebar.slider("Distance Resolution (rho)", min_value=1, max_value=10, value=1)
    theta = st.sidebar.slider("Angle in Degrees Resolution (theta)", min_value=1, max_value=180, value=1)
    threshold = st.sidebar.slider("Threshold", min_value=1, max_value=500, value=100)
    minLineLength = st.sidebar.slider("Minimum Line Length", min_value=1, max_value=500, value=50)
    maxLineGap = st.sidebar.slider("Maximum Line Gap", min_value=1, max_value=100, value=10)

if op == 'hough_circles':
    st.sidebar.markdown("### Hough Circle Transform Parameters")
    dp = st.sidebar.slider("Inverse Ratio of Resolution (dp)", min_value=1, max_value=10, value=1)
    minDist = st.sidebar.slider("Minimum Distance Between Circles (minDist)", min_value=1, max_value=500, value=20)
    param1 = st.sidebar.slider("Canny Edge Detector Threshold (param1)", min_value=1, max_value=500, value=100)
    param2 = st.sidebar.slider("Accumulator Threshold for Circle Centers (param2)", min_value=1, max_value=500, value=70, step=1)
    minRadius = st.sidebar.slider("Minimum Circle Radius (minRadius)", min_value=0, max_value=100, value=20)
    maxRadius = st.sidebar.slider("Maximum Circle Radius (maxRadius)", min_value=0, max_value=200, value=80)

if op in ['morph_erode', 'morph_dilate', 'morph_open', 'morph_close', 'morph_gradient', 'morph_skeletonization', 'morph_tophat']:
    st.sidebar.markdown("### Morphological Operation Parameters")
    if op not in ['morph_skeletonization', 'morph_tophat']:
        iterations = st.sidebar.slider("Number of Iterations", min_value=1, max_value=10, value=1)
    morph_shapes = {
        "Rectangle": cv2.MORPH_RECT,
        "Ellipse": cv2.MORPH_ELLIPSE,
        "Cross": cv2.MORPH_CROSS,
        "Diamond": cv2.MORPH_DIAMOND,
    }

    with st.sidebar.popover("🎛️ Select Morphological Shape"):
        st.markdown("### Morphological Shape")
        selected_morph_shape_name = st.radio(
            "Select shape:",
            options=list(morph_shapes.keys()),
            index=0,  # "Rectangle" por defecto
        )

    # Extraer el flag de OpenCV correspondiente
    selected_morph_shape = morph_shapes[selected_morph_shape_name]

# --- MAIN PROCESSING AREA ---
if uploaded_file is not None:
    image = cv2.imread(temp_path, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if img_rgb.shape[-1] == 4:
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_RGBA2RGB)

    result_img = None
    code_snippet = ""
    custom_result = None
    custom_success = False

    # ==========================================
    # 1. CÁLCULO DEL FILTRO DE OPENCV
    # ==========================================
    if op == 'none':
        result_img = img_rgb.copy()
        code_snippet = "img_out = img_in"

    elif op == 'gray':
        result_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        code_snippet = "img_out = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)"

    elif op == 'hsv':
        result_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        code_snippet = "img_out = cv2.cvtColor(img_in, cv2.COLOR_RGB2HSV)"

    elif op == 'chromatic_coordinates':
        sum_channels = np.sum(img_rgb.astype(np.float32), axis=2, keepdims=True)
        sum_channels[sum_channels == 0] = 1e-6
        chromatic_coords = img_rgb.astype(np.float32) / sum_channels
        result_img = (chromatic_coords * 255).astype(np.uint8)
        code_snippet = "sum_channels = np.sum(img_in.astype(np.float32), axis=2, keepdims=True)\nsum_channels[sum_channels == 0] = 1e-6\nchromatic_coords = img_in.astype(np.float32) / sum_channels\nimg_out = (chromatic_coords * 255).astype(np.uint8)"

    elif op == 'white_patch':
        img_rgb_float = img_rgb.astype(np.float32)
        max_per_channel = np.max(img_rgb_float, axis=(0, 1), keepdims=True)
        max_per_channel[max_per_channel == 0] = 1e-6
        white_patch_corrected = (img_rgb_float / max_per_channel) * 255.0
        result_img = np.clip(white_patch_corrected, 0, 255).astype(np.uint8)
        code_snippet = "img_rgb_float = img_in.astype(np.float32)\nmax_per_channel = np.max(img_rgb_float, axis=(0, 1), keepdims=True)\nmax_per_channel[max_per_channel == 0] = 1e-6\nwhite_patch_corrected = (img_rgb_float / max_per_channel) * 255.0\nimg_out = np.clip(white_patch_corrected, 0, 255).astype(np.uint8)"

    elif op == 'connected_components':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # Se aplica el algoritmo de componentes conexas (Conectividad 8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img_gray, connectivity=8)
        #num_labels, labels, stats, centroids = connected_components_with_stats_numpy(binary_mask)

        # Imagen para dibujar los resultados
        result_img = img_gray.copy()
        result_img = cv2.cvtColor(result_img, cv2.COLOR_GRAY2RGB)

        # Recorrer cada región encontrada (la etiqueta 0 es el fondo, empezamos en 1)
        for i in range(1, num_labels):
            # Extraer límites de la bounding box (AABB)
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]

            # Filtrar pequeñas regiones de ruido (opcional)
            if area > 200:
                # Dibujar el Bounding Box en la imagen (Cuadro amarillo/verde)
                cv2.rectangle(result_img, (x, y), (x + w, y + h), (255, 255, 0), 2)

                # Numerar/Etiquetar el componente (Escribir el ID de la región)
                cv2.putText(result_img, f"#{i}", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        code_snippet = "img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nnum_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img_gray, connectivity=8)\nresult_img = img_gray.copy()\nresult_img = cv2.cvtColor(result_img, cv2.COLOR_GRAY2RGB)\n# Recorrer cada región encontrada (la etiqueta 0 es el fondo, empezamos en 1)\nfor i in range(1, num_labels):\n    # Extraer límites de la bounding box (AABB)\n    x = stats[i, cv2.CC_STAT_LEFT]\n    y = stats[i, cv2.CC_STAT_TOP]\n    w = stats[i, cv2.CC_STAT_WIDTH]\n    h = stats[i, cv2.CC_STAT_HEIGHT]\n    area = stats[i, cv2.CC_STAT_AREA]\n    # Filtrar pequeñas regiones de ruido (opcional)\n    if area > 200:\n        cv2.rectangle(result_img, (x, y), (x + w, y + h), (255, 255, 0), 2)\n        cv2.putText(result_img, f\"#{i}\", (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)"
    
    elif op == 'resize_interpolation':
        new_width = int(img_rgb.shape[1] * new_scale)
        new_height = int(img_rgb.shape[0] * new_scale)
        result_img = cv2.resize(img_rgb, (new_width, new_height), interpolation=selected_interpolation)
        code_snippet = f"new_width = int(img_in.shape[1] * {new_scale})\nnew_height = int(img_in.shape[0] * {new_scale})\nimg_out = cv2.resize(img_in, (new_width, new_height), interpolation={selected_interpolation})"
    elif op == 'negative':
        result_img = cv2.bitwise_not(img_rgb)
        code_snippet = "img_out = cv2.bitwise_not(img_in)"

    elif op == 'log':
        c = 255 / np.log(1 + img_rgb.max().astype(np.float32))
        x = np.arange(0, 256, dtype=np.float32)
        tabla = (c * np.log(1 + x)).astype(np.uint8)
        result_img = cv2.LUT(img_rgb, tabla)        
        code_snippet = "c = 255 / np.log(1 + img_in.max().astype(np.float32))\nx = np.arange(0, 256, dtype=np.float32)\ntabla = (c * np.log(1 + x)).astype(np.uint8)\nimg_out = cv2.LUT(img_in, tabla)"

    elif op == 'gamma':
        table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
        result_img = cv2.LUT(img_rgb, table)
        code_snippet = f"gamma = {gamma}\ntable = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)\nimg_out = cv2.LUT(img_in, table)"

    elif op == 'contrast_stretching_auto':
        result_img = cv2.normalize(img_rgb, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        code_snippet = "img_out = cv2.normalize(img_in, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)"

    elif op == 'contrast_stretching_manual':
        r = img_rgb.astype(float)
        L_minus_1 = 255.0
        r1, s1 = r_min, s_min
        r2, s2 = r_max, s_max
        condiciones = [(r < r1), (r >= r1) & (r <= r2), (r > r2)]
        func_tramo1 = lambda r: (s1 / max(r1, 1e-5)) * r
        func_tramo2 = lambda r: ((s2 - s1) / max(r2 - r1, 1e-5)) * (r - r1) + s1
        func_tramo3 = lambda r: ((L_minus_1 - s2) / max(L_minus_1 - r2, 1e-5)) * (r - r2) + s2

        result_img = np.piecewise(r, condiciones, [func_tramo1, func_tramo2, func_tramo3])
        result_img = np.clip(result_img, 0, 255).astype(np.uint8)
        code_snippet = f"r = img_in.astype(float)\nL_minus_1 = 255.0\nr1, s1 = r_min, s_min\nr2, s2 = r_max, s_max\ncondiciones = [(r < r1),(r >= r1) & (r <= r2),(r > r2)]\nfunc_tramo1 = lambda r: (s1 / max(r1, 1e-5)) * r\nfunc_tramo2 = lambda r: ((s2 - s1) / max(r2 - r1, 1e-5)) * (r - r1) + s1\nfunc_tramo3 = lambda r: ((L_minus_1 - s2) / max(L_minus_1 - r2, 1e-5)) * (r - r2) + s2\nresult_img = np.piecewise(r, condiciones, [func_tramo1, func_tramo2, func_tramo3])\nimg_out = np.clip(result_img, 0, 255).astype(np.uint8)"

    elif op == 'intensity_slicing':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        result_img = cv2.inRange(img_gray, threshold_min, threshold_max)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nimg_out = cv2.inRange(img_gray, threshold_min, threshold_max)"

    elif op == "intensity_slicing_preserve":
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        mascara_agua = cv2.inRange(img_gray, threshold_min, threshold_max)
        result_img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
        result_img[mascara_agua == 255] = [0, 120, 255]
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nmascara_agua = cv2.inRange(img_gray, threshold_min, threshold_max)\nimg_out = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)\nimg_out[mascara_agua == 255] = [0, 120, 255]"

    elif op == 'bit_plane_slicing_visualization':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        mascara_bit = 1 << bit_plane
        plano_extraido = cv2.bitwise_and(img_gray, mascara_bit)
        result_img = np.where(plano_extraido > 0, 255, 0).astype(np.uint8)    
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nmascara_bit = 1 << bit_plane\nplano_extraido = cv2.bitwise_and(img_gray, mascara_bit)\nimg_out = np.where(plano_extraido > 0, 255, 0).astype(np.uint8)"

    elif op == 'bit_plane_slicing_reconstruction':
        result_img = np.zeros_like(img_rgb, dtype=np.uint8)
        for i in range(bit_plane, 8):
            mask = (img_rgb & (1 << i)) > 0
            result_img |= mask.astype(np.uint8) << i
        code_snippet = f"result_img = np.zeros_like(img_in, dtype=np.uint8)\nfor i in range({bit_plane}, 8):\n    mask = (img_rgb & (1 << i)) > 0\n    img_out |= mask.astype(np.uint8) << i"

    elif op == 'equalize':
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        result_img = cv2.equalizeHist(gray)
        code_snippet = "gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nimg_out = cv2.equalizeHist(gray)"

    elif op == "clahe":
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)     
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
        result_img = clahe.apply(img_gray)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nclahe = cv2.createCLAHE(clipLimit={clip_limit}, tileGridSize=({grid_size}, {grid_size}))\nimg_out = clahe.apply(img_gray)"

    elif op == 'threshold':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        _, result_img = cv2.threshold(img_gray, thresh_val, 255, cv2.THRESH_BINARY)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\n_, img_out = cv2.threshold(img_gray, {thresh_val}, 255, cv2.THRESH_BINARY)"

    elif op == "threshold_auto_otsu":
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        thresh_calc, result_img = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        code_snippet = f"# Otsu automatically calculated the threshold: {thresh_calc}\nimg_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\n_, img_out = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)"

    elif op == "threshold_auto_zack":
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        thresh_calc, result_img = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        code_snippet = f"# Zack automatically calculated the threshold: {thresh_calc}\nimg_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\n_, img_out = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)"

    elif op == "threshold_color":
        # Cálculo de los límites inferior y superior de la caja 3D
        lower_bound = np.array([
            max(0, R_p - s1 / 2.0),
            max(0, G_p - s2 / 2.0),
            max(0, B_p - s3 / 2.0)
        ], dtype=np.uint8)

        upper_bound = np.array([
            min(255, R_p + s1 / 2.0),
            min(255, G_p + s2 / 2.0),
            min(255, B_p + s3 / 2.0)
        ], dtype=np.uint8)

        # Binarización multicanal
        result_img = cv2.inRange(img_rgb, lower_bound, upper_bound)
        code_snippet = f"# Compute 3D Bounding Box limits\nlower_bound = np.array([max(0, R_p - s1/2), max(0, G_p - s2/2), max(0, B_p - s3/2)], dtype=np.uint8)\nupper_bound = np.array([min(255, R_p + s1/2), min(255, G_p + s2/2), min(255, B_p + s3/2)], dtype=np.uint8)\n# Binary mask output\nimg_out = cv2.inRange(img_in, lower_bound, upper_bound)" 

    elif op == 'blur_box':
        result_img = cv2.boxFilter(img_rgb, ddepth=-1, ksize=(ksize, ksize), normalize=True)
        code_snippet = f"img_out = cv2.boxFilter(img_in, ddepth=-1, ksize=(ksize, ksize), normalize=True)"

    elif op == 'blur_gaussian':
        result_img = cv2.GaussianBlur(img_rgb, (ksize, ksize), sigma)
        code_snippet = f"img_out = cv2.GaussianBlur(img_in, (ksize, ksize), sigma)"

    elif op == 'blur_median':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
        result_img = cv2.medianBlur(img_gray, ksize)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_BGR2GRAY)\nimg_out = cv2.medianBlur(img_gray, ksize)"

    elif op == 'sharpening':
        # Sharpening (Unsharp Mask: Original + alpha*(Original - Blurred))
        #blurred = cv2.blur(img_rgb, (ksize, ksize))
        #result_img = np.clip(img_rgb.astype(np.int16) + (img_rgb.astype(np.int16) - blurred.astype(np.int16)), 0, 255).astype(np.uint8)

        # Convertir la imagen a float32 para evitar truncamientos
        img_float = img_rgb.astype(np.float32)

        # Definir el kernel de sharpening (realza el centro, penaliza los vecinos)
        # Kernel exacto
        #kernel = np.array([[-1/9, -1/9, -1/9],
        #                [-1/9, 17/9, -1/9],
        #                [-1/9, -1/9, -1/9]], dtype=np.float32)

        # Si quieres un enfoque más agresivo, puedes usar este kernel:
        # kernel = np.array([[-1, -1, -1],
        #                    [-1,  9, -1],
        #                    [-1, -1, -1]])
        # Crear matriz con -1 / (ksize^2) en todas las celdas (-BoxFilter)
        kernel = -alpha*np.ones((ksize, ksize), dtype=np.float32) / (ksize**2)

        # Sumar 2 al centro (2 * I - BoxFilter)
        center = ksize // 2
        kernel[center, center] += 1.0 + alpha

        # Aplicar el filtro convolucional
        result_img = cv2.filter2D(img_float, -1, kernel)
        result_img = np.clip(result_img, 0, 255).astype(np.uint8)
        code_snippet = f"# Sharpening (Unsharp Mask: Original + alpha*(Original - Blurred))\nimg_float = img_in.astype(np.float32)\nkernel = -alpha*np.ones((ksize, ksize), dtype=np.float32) / (ksize**2)\ncenter = ksize // 2\nkernel[center, center] += 1.0 + alpha\nimg_out = cv2.filter2D(img_float, -1, kernel)\nimg_out = np.clip(img_out, 0, 255).astype(np.uint8)"

    elif op == 'sobel':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # Convertir a float64 para no perder gradientes negativos
        if dx == 1 and dy == 1:
            # Calcular magnitud real: sqrt(Sobel_x^2 + Sobel_y^2)
            sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=ksize)
            sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=ksize)
            sobel_img = cv2.magnitude(sobel_x, sobel_y)
            # derivada cruzada de segundo orden ($\frac{\partial^2 I}{\partial x \partial y}$).
            #sobel_img = cv2.Sobel(img_gray, cv2.CV_64F, 1, 1, ksize=ksize)
    
        else:
            # Dirección individual (X o Y)
            sobel_img = cv2.Sobel(img_gray, cv2.CV_64F, dx, dy, ksize=ksize)

        # Escalar de vuelta a 8 bits [0, 255]
        result_img = cv2.convertScaleAbs(sobel_img)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nif dx == 1 and dy == 1:\n    sobel_x = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=ksize)\n    sobel_y = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=ksize)\n    sobel_img = cv2.magnitude(sobel_x, sobel_y)\nelse:\n    sobel_img = cv2.Sobel(img_gray, cv2.CV_64F, dx, dy, ksize=ksize)\nimg_out = cv2.convertScaleAbs(sobel_img)"

    elif op == 'laplacian':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # see documentation: ksize=1 uses the 3x3 classic kernel
        laplacian = cv2.Laplacian(img_gray, cv2.CV_64F, ksize=ksize)
        result_img = cv2.convertScaleAbs(laplacian)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\n# see documentation: ksize=1 uses the 3x3 classic kernel\nlaplacian = cv2.Laplacian(img_gray, cv2.CV_64F, ksize=ksize)\nimg_out = cv2.convertScaleAbs(laplacian)"

    elif op == 'laplacian_of_gaussian':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(img_gray, (ksize, ksize), sigma)
        laplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize=ksize_log)
        result_img = cv2.convertScaleAbs(laplacian)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nblurred = cv2.GaussianBlur(img_gray, (ksize, ksize), sigma)\nlaplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize={ksize_log})\nimg_out = cv2.convertScaleAbs(laplacian)"

    elif op == 'canny':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # ksize=(0,0) indica que el tamaño del kernel se calculará automáticamente a partir de sigma
        blur = cv2.GaussianBlur(img_gray, ksize=(0, 0), sigmaX=sigma)
        result_img = cv2.Canny(blur, min, max, apertureSize=3, L2gradient=True)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\n# ksize=(0,0) indica que el tamaño del kernel se calculará automáticamente a partir de sigma\nblur = cv2.GaussianBlur(img_gray, (0, 0), sigmaX=sigma)\nimg_out = cv2.Canny(blur, min, max, apertureSize=3, L2gradient=True)"

    elif op == 'hough':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(img_gray, min, max, apertureSize=3)
        # Parameters:
        # - image: Edge image
        # - rho: Precision in pixels (1 is usually sufficient)
        # - theta: Precision in degrees (np.pi/180 is 1 degree)
        # - threshold: Minimum votes to be considered a line (e.g., 100 aligned points)
        # - minLineLength: Minimum length to be considered a line
        # - maxLineGap: Maximum gap between points to join them into a single line
        lines = cv2.HoughLinesP(edges, rho=rho, theta=np.deg2rad(theta), threshold=threshold, minLineLength=minLineLength, maxLineGap=maxLineGap)
        result_img = img_rgb.copy()
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line.ravel()
                cv2.line(result_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nedges = cv2.Canny(img_gray, min, max, apertureSize=3)\n# Parameters:\n# - image: Edge image\n# - rho: Precision in pixels (1 is usually sufficient)\n# - theta: Precision in degrees (np.pi/180 is 1 degree)\n# - threshold: Minimum votes to be considered a line (e.g., 100 aligned points)\n# - minLineLength: Minimum length to be considered a line\n# - maxLineGap: Maximum gap between points to join them into a single line\nlines = cv2.HoughLinesP(edges, rho=rho, theta=np.deg2rad(theta), threshold=threshold, minLineLength=minLineLength, maxLineGap=maxLineGap)\nimg_out = img_in.copy()\nif lines is not None:\n    for line in lines:\n        x1, y1, x2, y2 = line[0]\n        cv2.line(img_out, (x1, y1), (x2, y2), (255, 0, 0), 2)"
    
    if op == 'hough_circles':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # ksize recommended to be 5
        img_gray = cv2.medianBlur(img_gray, ksize)
        # Parameters:
        # method: HOUGH_GRADIENT is the classic method used in this example.
        # dp: Inverse resolution ratio (1 = same resolution, 2 = half resolution).
        #     Use 1.2 or 1.5 to filter out noise.
        # minDist: Minimum distance between circle centers (Important to avoid detecting the same coin twice!)
        # param1: Upper threshold for the internal Canny edge detector.
        # param2: Accumulator threshold (votes). Lower values ​​result in more false circle detections.
        # minRadius / maxRadius: Limits the size of the objects you are looking for.
        circles = cv2.HoughCircles(img_gray, cv2.HOUGH_GRADIENT, dp=dp, minDist=minDist,
                                   param1=param1, param2=param2,
                                   minRadius=minRadius, maxRadius=maxRadius)
        result_img = img_rgb.copy()
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for i in circles[0, :]:
                center = (i[0], i[1])
                radius = i[2]
                cv2.circle(result_img, center, radius, (0, 255, 0), 2)
                cv2.circle(result_img, center, 2, (0, 0, 255), 3)
        code_snippet = f"img_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\n# ksize recommended to be 5\nimg_gray = cv2.medianBlur(img_gray, ksize)\n# Parameters:\n# method: HOUGH_GRADIENT is the classic method used in this example\n# dp: Inverse resolution ratio (1 = same resolution, 2 = half resolution)\n#     Use 1.2 or 1.5 to filter out noise\n# minDist: Minimum distance between circle centers (Important to avoid detecting the same coin twice!)\n# param1: Upper threshold for the internal Canny edge detector\n# param2: Accumulator threshold (votes). Lower values ​​result in more false circle detections\n# minRadius / maxRadius: Limits the size of the objects you are looking for.\ncircles = cv2.HoughCircles(img_gray, cv2.HOUGH_GRADIENT, dp=dp, minDist=minDist, param1=param1, param2=param2, minRadius=minRadius, maxRadius=maxRadius)\nimg_out = img_in.copy()\nif circles is not None:\n    circles = np.uint16(np.around(circles))\n    for i in circles[0, :]:\n        center = (i[0], i[1])\n        radius = i[2]\n        cv2.circle(img_out, center, radius, (0, 255, 0), 2)\n        cv2.circle(img_out, center, 2, (0, 0, 255), 3)"

    elif op == 'morph_erode':
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))
        result_img = cv2.erode(img_rgb, kernel, iterations=iterations)
        code_snippet = f"kernel = cv2.getStructuringElement({selected_morph_shape}, (ksize, ksize))\nimg_out = cv2.erode(img_in, kernel, iterations=iterations)"

    elif op == 'morph_dilate':
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))
        result_img = cv2.dilate(img_rgb, kernel, iterations=iterations)
        code_snippet = f"kernel = cv2.getStructuringElement({selected_morph_shape}, (ksize, ksize))\nimg_out = cv2.dilate(img_in, kernel, iterations=iterations)"

    elif op == 'morph_open':
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))
        result_img = cv2.morphologyEx(img_rgb, cv2.MORPH_OPEN, kernel, iterations=iterations)
        code_snippet = f"kernel = cv2.getStructuringElement({selected_morph_shape}, (ksize, ksize))\nimg_out = cv2.morphologyEx(img_in, cv2.MORPH_OPEN, kernel, iterations=iterations)"

    elif op == 'morph_close':
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))
        result_img = cv2.morphologyEx(img_rgb, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        code_snippet = f"kernel = cv2.getStructuringElement({selected_morph_shape}, (ksize, ksize))\nimg_out = cv2.morphologyEx(img_in, cv2.MORPH_CLOSE, kernel, iterations=iterations)"

    elif op == 'morph_gradient':
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))
        result_img = cv2.morphologyEx(img_rgb, cv2.MORPH_GRADIENT, kernel, iterations=iterations)
        code_snippet = f"kernel = cv2.getStructuringElement({selected_morph_shape}, (ksize, ksize))\nimg_out = cv2.morphologyEx(img_in, cv2.MORPH_GRADIENT, kernel, iterations=iterations)"

    elif op == 'morph_skeletonization':
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        img_skel = img_gray.copy()
        # Inicializar la imagen esqueleto
        skeleton = np.zeros_like(img_skel, dtype=np.uint8)

        # Crear el kernel para la operación morfológica
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))

        # Iterar hasta que no queden más píxeles blancos
        while True:
            eroded = cv2.erode(img_skel, kernel)
            temp = cv2.dilate(eroded, kernel)
            temp = cv2.subtract(img_skel, temp)
            skeleton = cv2.bitwise_or(skeleton, temp)
            img_skel = eroded.copy()
            if cv2.countNonZero(img_skel) == 0:
                break

        result_img = skeleton
        code_snippet = f"# Morphological Skeletonization\nimg_gray = cv2.cvtColor(img_in, cv2.COLOR_RGB2GRAY)\nimg_skel = img_gray.copy()# Inicializar la imagen esqueleto\nskeleton = np.zeros_like(img_skel)\nkernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))\nwhile True:\n    eroded = cv2.erode(img_skel, kernel)\n    temp = cv2.dilate(eroded, kernel)\n    temp = cv2.subtract(img_skel, temp)\n    skeleton = cv2.bitwise_or(skeleton, temp)\n    img_skel = eroded.copy()\n    if cv2.countNonZero(img_skel) == 0:\n        break\nimg_out = skeleton"
    
    elif op == 'morph_tophat':
        kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))
        result_img = cv2.morphologyEx(img_rgb, cv2.MORPH_TOPHAT, kernel)
        code_snippet = f"kernel = cv2.getStructuringElement(selected_morph_shape, (ksize, ksize))\nimg_out = cv2.morphologyEx(img_in, cv2.MORPH_TOPHAT, kernel)"
    
    # ==========================================
    # 2. EJECUCIÓN CÓDIGO DEL ALUMNO
    # ==========================================
    if button_run_code and text_area_code.strip() != "":
        local_env = {
            'img_in': img_rgb.copy(), 
            'cv2': cv2, 
            'np': np
        }

        try:
            exec(text_area_code, globals(), local_env)
            if 'img_out' in local_env:
                custom_result = local_env['img_out']
                custom_success = True
            else:
                st.error("⚠️ Error: You must assign the final image to a variable named `img_out`.")
        except Exception as e:
            st.error(f"⚠️ **Code Execution Error:** {e}")


    # ==========================================
    # 3. RENDERIZADO DE LA INTERFAZ CON PESTAÑAS
    # ==========================================
    col1, col2 = st.columns(2)

    if op.startswith("_"):
        st.warning("Please select a valid method from the menu.")
    else:
        # --- COLUMNA 1: ORIGINAL IMAGE ---
        with col1:
            st.markdown("<div style='height: 3.5rem;'></div>", unsafe_allow_html=True)
            st.subheader("Original Image")
            st.image(img_rgb, width='stretch')

            # Doble pestaña para la Imagen Original
            tab_hist_orig, tab_3d_orig = st.tabs(["📊 2D Histogram", "🧊 3D Color Space"])
            with tab_hist_orig:
                render_2d_histogram(img_rgb)
            with tab_3d_orig:
                render_3d_color_space(img_rgb, key="3d_orig")

        # --- COLUMNA 2: PROCESSING RESULTS ---
        with col2:
            st.subheader("Processing Results")
            tab1, tab2, tab3 = st.tabs(["🏛️ OpenCV Filter", "👨‍💻 My Custom Code", "🔍 Diff (Compare)"])
            
            # PESTAÑA 1: Filtro de OpenCV
            with tab1:
                st.image(result_img, width='stretch', clamp=True)
                if op in ['threshold_auto_otsu', 'threshold_auto_zack']:
                    st.caption(f"Automatically found threshold: {thresh_calc}")
                
                # Doble pestaña para OpenCV Result
                tab_hist_cv, tab_3d_cv = st.tabs(["📊 2D Histogram", "🧊 3D Color Space"])
                with tab_hist_cv:
                    render_2d_histogram(result_img)
                with tab_3d_cv:
                    render_3d_color_space(result_img, key="3d_cv")

            # PESTAÑA 2: Código del Alumno
            with tab2:
                if custom_success:
                    st.image(custom_result, width='stretch', clamp=True)
                    
                    # Doble pestaña para Custom Result
                    tab_hist_custom, tab_3d_custom = st.tabs(["📊 2D Histogram", "🧊 3D Color Space"])
                    with tab_hist_custom:
                        render_2d_histogram(custom_result)
                    with tab_3d_custom:
                        render_3d_color_space(custom_result, key="3d_custom")
                elif button_run_code and not custom_success:
                    st.error("Your code failed to execute properly. Check the error message above.")
                else:
                    st.info("👆 Write and run your code in the sidebar to see the result here.")
                    
            # PESTAÑA 3: Mapa de Diferencia
            with tab3:
                if custom_success:
                    if result_img.shape == custom_result.shape and result_img.dtype == custom_result.dtype:
                        diff = cv2.absdiff(result_img, custom_result)
                        st.image(diff, width='stretch', clamp=True)

                        # Doble pestaña para Diff Result
                        tab_hist_diff, tab_3d_diff = st.tabs(["📊 2D Histogram", "🧊 3D Color Space"])
                        with tab_hist_diff:
                            render_2d_histogram(diff)
                        with tab_3d_diff:
                            render_3d_color_space(diff, key="3d_diff")
                    else:
                        st.warning("⚠️ **Cannot compare:** The images have different dimensions, channels, or data types.")
                        st.write(f"- OpenCV shape: {result_img.shape}, dtype: {result_img.dtype}")
                        st.write(f"- Custom shape: {custom_result.shape}, dtype: {custom_result.dtype}")
                else:
                    st.info("Run your custom code to compare it mathematically with the selected OpenCV filter.")

            st.markdown("---")
            
            # ==========================================
            # 4. EXPORTAR Y DESCARGAR
            # ==========================================
            img_to_download = custom_result if (button_run_code and custom_success) else result_img
            
            if img_to_download is not None:
                if len(img_to_download.shape) == 3:
                    img_to_encode = cv2.cvtColor(img_to_download, cv2.COLOR_RGB2BGR)
                else:
                    img_to_encode = img_to_download

                is_success, buffer = cv2.imencode(".png", img_to_encode)
                
                if is_success:
                    st.download_button(
                        label="💾 Download Result Image (PNG)",
                        data=buffer.tobytes(),
                        file_name="cv_result.png",
                        mime="image/png"
                    )

        st.markdown("### 📚 OpenCV Reference Code for selected filter:")
        st.code(code_snippet, language='python')

else:
    st.info("👈 Please, upload an image from the sidebar to get started.")