import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import r2_score
from io import StringIO
import sys

# --- CHECK FOR EXCEL DEPENDENCY ---
# openpyxl is needed for pandas to read .xlsx files
try:
    import openpyxl
except ImportError:
    st.error(
        "Dependency Missing: To read Excel files (.xlsx), please install 'openpyxl'.\n"
        "Run this command in your terminal: `pip install openpyxl`"
    )
    st.stop()
# ------------------------------------

# Define default support locations
DEFAULT_SUPPORTS = {
    'X': [0.0, 500.0, 500.0, 0.0],
    'Y': [0.0, 0.0, 400.0, 400.0]
}

# --- Calculation Function (Unchanged, remains robust) ---

def calculate_plane_and_shims(df_measured: pd.DataFrame, df_supports: pd.DataFrame):
    """
    Performs Multiple Linear Regression to find the ideal plane and calculates shim heights.
    The Z data is centered for numerical stability before calculation.
    
    Parameters:
    -----------
    df_measured : pd.DataFrame
        DataFrame containing measured coordinates with columns ['X', 'Y', 'Z']
    df_supports : pd.DataFrame
        DataFrame containing support locations with columns ['Support ID', 'X', 'Y']
    
    Returns:
    --------
    tuple: (plane_equation, stats_output, df_results, ideal_z_func, residuals_data)
    """
    # 1. Prepare data for regression
    X_measured = df_measured['X'].values
    Y_measured = df_measured['Y'].values
    Z_measured_raw = df_measured['Z'].values
    
    # --- NUMERICAL STABILITY IMPROVEMENT: Center the Z-data ---
    Z_offset = np.mean(Z_measured_raw)
    Z_measured = Z_measured_raw - Z_offset
    # --- END STABILITY IMPROVEMENT ---
    
    # Check for duplicate points
    coords = np.column_stack([X_measured, Y_measured, Z_measured_raw])
    unique_coords = np.unique(coords, axis=0)
    if len(unique_coords) < len(coords):
        st.warning(f"⚠️ Warning: {len(coords) - len(unique_coords)} duplicate points detected and will be used in calculation.")
    
    # Check for sufficient spatial distribution
    x_range = np.ptp(X_measured)  # Peak-to-peak range
    y_range = np.ptp(Y_measured)
    if x_range < 1e-6 or y_range < 1e-6:
        return None, "Error: Points do not span sufficient area in X or Y direction. Cannot define a meaningful plane.", None, None, None
    
    # Create the design matrix A: [X, Y, 1] for the equation Z = aX + bY + c'
    A = np.vstack([X_measured, Y_measured, np.ones(len(X_measured))]).T
    
    # 2. Calculate the plane using Least Squares (MLR)
    try:
        # np.linalg.lstsq solves the system Ax = b for x (the coefficients)
        coeffs, residuals_sum, rank, s = np.linalg.lstsq(A, Z_measured, rcond=None)
        
        # Check for collinearity or rank deficiency
        if rank < 3:
            return None, "Error: Points are collinear or do not span a 2D space. Cannot define a unique plane.", None, None, None
        
        a, b, c_prime = coeffs
        
        # Recalculate the true intercept c = c' + Z_offset
        c = c_prime + Z_offset
        
    except np.linalg.LinAlgError:
        return None, "Calculation Error: Could not solve the linear system.", None, None, None

    # Function to calculate Ideal Z on the fitted plane
    def ideal_z(x, y):
        # Use the true intercept c
        return a * x + b * y + c

    # 3. Statistical Analysis (Use Z_measured_raw for correct R²)
    Z_predicted = ideal_z(X_measured, Y_measured)
    
    # R-squared (Must use original Z data)
    r_squared = r2_score(Z_measured_raw, Z_predicted)
    
    # Residuals and statistics
    residuals = Z_measured_raw - Z_predicted
    max_deviation = np.max(np.abs(residuals))
    mean_absolute_error = np.mean(np.abs(residuals))
    std_error = np.std(residuals)
    rms_error = np.sqrt(np.mean(residuals**2))
    
    # Store residuals data for visualization
    residuals_data = pd.DataFrame({
        'X': X_measured,
        'Y': Y_measured,
        'Z_Measured': Z_measured_raw,
        'Z_Predicted': Z_predicted,
        'Residual': residuals
    })
    
    # 4. Shim Plate Calculation
    
    # Calculate Z_Ideal height at support locations
    df_supports['Z_Ideal'] = ideal_z(df_supports['X'].values, df_supports['Y'].values)
    
    # Define Reference Plane: Z_ref = lowest Z_Ideal among the four supports
    Z_ref = df_supports['Z_Ideal'].min()
    
    # Calculate Shim Plate Height: Shim Height = Z_Ideal - Z_ref
    df_supports['Shim Height (Required)'] = df_supports['Z_Ideal'] - Z_ref
    
    # Format results for display table
    df_results = df_supports[['Support ID', 'X', 'Y', 'Z_Ideal', 'Shim Height (Required)']].copy()
    df_results['Z_Ideal'] = df_results['Z_Ideal'].round(4)
    df_results['Shim Height (Required)'] = df_results['Shim Height (Required)'].round(4)
    
    # Output packaging
    plane_equation = f"Z = {a:.6f}X + {b:.6f}Y + {c:.6f}"
    stats_output = {
        'a': a, 
        'b': b, 
        'c': c,
        'R²': r_squared,
        'Max Deviation': max_deviation,
        'Mean Absolute Error': mean_absolute_error,
        'Std Error': std_error,
        'RMS Error': rms_error,
        'Z_ref': Z_ref
    }
    
    return plane_equation, stats_output, df_results, ideal_z, residuals_data

# --- Main Streamlit Application Section ---

st.set_page_config(layout="wide", page_title="3D MLR Plane & Shim Calculator")

st.title("📏 3D MLR Plane & Shim Calculator")
st.markdown("Uses Multiple Linear Regression (MLR) to find the Best-Fit Ideal Plane from measured 3D coordinates and calculates the required shim heights for four designated support locations.")

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Settings")
    
    unit_system = st.radio(
        "Unit System",
        options=["mm", "inches"],
        index=0,
        help="Select the measurement unit for display"
    )
    
    show_residuals = st.checkbox(
        "Show Residual Vectors",
        value=False,
        help="Display vertical lines showing deviation from fitted plane"
    )
    
    tolerance_check = st.checkbox(
        "Enable Tolerance Checking",
        value=False,
        help="Check if shim heights exceed specified limits"
    )
    
    if tolerance_check:
        max_shim = st.number_input(
            f"Maximum Shim Height ({unit_system})",
            min_value=0.0,
            value=10.0,
            step=0.1,
            help="Alert if any shim height exceeds this value"
        )

# --- Section 1 & 2: Input Handling ---

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Measured Coordinates Data (X, Y, Z)")
    
    # Example data for demonstration
    example_data = (
        "0.0, 0.0, 10.01\n"
        "100.0, 0.0, 10.03\n"
        "0.0, 100.0, 10.05\n"
        "100.0, 100.0, 10.06\n"
        "25.0, 50.0, 10.03\n"
        "75.0, 25.0, 10.04\n"
        "50.0, 75.0, 10.07\n"
        "200.0, 50.0, 10.08\n"
        "150.0, 150.0, 10.09"
    )
    
    # File upload option (Now includes Excel formats)
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file",
        type=['csv', 'txt', 'xlsx', 'xls'],
        help="CSV/TXT: Columns X, Y, Z (with or without headers). Excel: Data must be in the first sheet, first three columns (X, Y, Z)"
    )
    
    measured_data_input = example_data # Default value (will be overwritten if file is uploaded)
    
    if uploaded_file is not None:
        try:
            # Check file type
            if uploaded_file.name.endswith(('xlsx', 'xls')):
                # Read Excel file, assuming data is in the first sheet and first three columns
                df_upload = pd.read_excel(uploaded_file, header=None, usecols=[0, 1, 2], engine='openpyxl')
                df_upload.columns = ['X', 'Y', 'Z']
            else:
                # Read CSV/TXT file
                df_upload = pd.read_csv(uploaded_file, header=None, names=['X', 'Y', 'Z'])
            
            # Convert DataFrame back to string format for unified processing and display
            measured_data_input = df_upload.to_csv(index=False, header=False)
            st.success(f"✅ Loaded {len(df_upload)} points from file: **{uploaded_file.name}**")
            
        except Exception as e:
            st.error(f"Error reading file. Ensure data is numeric and correctly placed in the first three columns. Details: {e}")
            
    # Main input area (Uses the example data or the uploaded data string)
    st.markdown("---")
    st.caption("Or manually paste/edit delimited data below (will override file data):")
    measured_data_input = st.text_area(
        f"Paste measured data (X, Y, Z) here - Units: {unit_system}",
        value=measured_data_input,
        height=200,
        help="Enter at least 3 non-collinear points. Format: X, Y, Z per line, separated by comma or space."
    )

with col2:
    st.header("2. Four Fixed Support Locations")
    
    # Prepare DataFrame for st.data_editor
    support_df_initial = pd.DataFrame(DEFAULT_SUPPORTS)
    support_df_initial.insert(0, 'Support ID', ['S1', 'S2', 'S3', 'S4'])
    support_df_initial.set_index('Support ID', inplace=True)
    
    # Support location input (data editor)
    support_data_editor = st.data_editor(
        support_df_initial,
        column_config={
            "X": st.column_config.NumberColumn(f"X-coordinate ({unit_system})", format="%.2f"),
            "Y": st.column_config.NumberColumn(f"Y-coordinate ({unit_system})", format="%.2f")
        },
        hide_index=False,
        num_rows="fixed",
        key="support_input"
    )

# --- Calculation Button ---
st.markdown("---")

col_calc1, col_calc2, col_calc3 = st.columns([1, 1, 1])
with col_calc2:
    calculate_button = st.button("🔬 Calculate Plane and Shims", type="primary", use_container_width=True)

if calculate_button:
    
    # --- Input Validation and Processing ---
    try:
        # Parse measured data
        lines = measured_data_input.strip().split('\n')
        data = []
        line_num = 0
        for line in lines:
            line_num += 1
            line = line.strip()
            if not line or line.startswith('#'):  # Skip empty lines and comments
                continue
            # Allow space or comma as delimiter
            parts = [float(p) for p in line.replace(',', ' ').split() if p]
            if len(parts) == 3:
                data.append(parts)
            elif len(parts) > 0:
                st.warning(f"⚠️ Line {line_num} has {len(parts)} values (expected 3). Skipping.")
        
        if len(data) < 3:
            st.error("❗ Requirement: At least 3 non-collinear measured points are required to define a plane.")
            st.stop()
        
        df_measured = pd.DataFrame(data, columns=['X', 'Y', 'Z'])
        st.success(f"✅ Successfully parsed {len(df_measured)} measurement points")
        
        # Parse support data
        df_supports = support_data_editor.reset_index()
        
    except ValueError as ve:
        st.error(f"❗ Data Error: Ensure all input data is numeric and correctly formatted (X, Y, Z). Details: {ve}")
        st.stop()
    except Exception as e:
        st.error(f"❗ An unexpected error occurred during input processing: {e}")
        st.stop()
    
    # --- Execute Main Calculation ---
    with st.spinner("Calculating plane fit and shim heights..."):
        plane_equation, stats_output, df_results, ideal_z_func, residuals_data = calculate_plane_and_shims(
            df_measured, df_supports.copy()
        )

    if plane_equation is None:
        st.error(stats_output)  # Display mathematical error message
        st.stop()

    # --- Section 3-5: Results Output ---
    st.success("✅ Calculation completed successfully!")
    st.header("📊 Multiple Linear Regression (MLR) Analysis Results")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("3. Ideal Plane Equation")
        st.info(f"$$ Z_{{ideal}} = {stats_output['a']:.6f}X + {stats_output['b']:.6f}Y + {stats_output['c']:.6f} $$")
        st.caption(f"Plain text: `{plane_equation.split('= ')[1]}`")
        
        st.subheader("4. Fit Quality Metrics")
        metrics_df = pd.DataFrame({
            "Metric": [
                "Coefficient 'a' (Slope X)", 
                "Coefficient 'b' (Slope Y)", 
                "Intercept 'c' (Z Intercept)", 
                "R-squared (R²)", 
                "Max Absolute Deviation",
                "Mean Absolute Error",
                "Standard Error",
                "RMS Error",
                f"Reference Plane (Z_ref)"
            ],
            "Value": [
                f"{stats_output['a']:.6f}",
                f"{stats_output['b']:.6f}",
                f"{stats_output['c']:.6f}",
                f"{stats_output['R²']:.6f}",
                f"{stats_output['Max Deviation']:.4f} {unit_system}",
                f"{stats_output['Mean Absolute Error']:.4f} {unit_system}",
                f"{stats_output['Std Error']:.4f} {unit_system}",
                f"{stats_output['RMS Error']:.4f} {unit_system}",
                f"{stats_output['Z_ref']:.4f} {unit_system}"
            ]
        })
        st.table(metrics_df.set_index('Metric'))
        
        # Fit quality interpretation
        r_squared = stats_output['R²']
        if r_squared > 0.99:
            st.success("🎯 Excellent fit (R² > 0.99)")
        elif r_squared > 0.95:
            st.info("✓ Good fit (R² > 0.95)")
        elif r_squared > 0.90:
            st.warning("⚠️ Acceptable fit (R² > 0.90)")
        elif r_squared == 0:
            st.error("❌ Indeterminate Fit (R² = 0) - This often means Z data has zero variance. Check your input.")
        else:
            st.error("❌ Poor fit (R² < 0.90) - Check data quality")
    
    with col4:
        st.subheader("5. Required Shim Plate Heights")
        st.caption(f"Shim heights are calculated relative to the lowest Z_Ideal (Z_ref = {stats_output['Z_ref']:.4f} {unit_system}).")
        
        # Check tolerance if enabled
        if tolerance_check:
            max_shim_value = df_results['Shim Height (Required)'].max()
            if max_shim_value > max_shim:
                st.error(f"⚠️ TOLERANCE EXCEEDED: Maximum shim height ({max_shim_value:.4f} {unit_system}) exceeds limit ({max_shim} {unit_system})")
            else:
                st.success(f"✅ All shim heights within tolerance (< {max_shim} {unit_system})")
        
        # Display table with conditional formatting
        def highlight_max(s):
            is_max = s == s.max()
            return ['background-color: yellow' if v else '' for v in is_max]
        
        st.dataframe(
            df_results.style.format({
                'X': f'{{:.2f}} {unit_system}',
                'Y': f'{{:.2f}} {unit_system}',
                'Z_Ideal': f'{{:.4f}} {unit_system}', 
                'Shim Height (Required)': f'{{:.4f}} {unit_system}'
            }).apply(highlight_max, subset=['Shim Height (Required)']),
            hide_index=True,
            use_container_width=True
        )
        
        # Download button for shim data
        csv_shim = df_results.to_csv(index=False)
        st.download_button(
            label="📥 Download Shim Data (CSV)",
            data=csv_shim,
            file_name=f"shim_heights_{unit_system}.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    # --- Residuals Table ---
    with st.expander("📋 View Detailed Residuals Analysis"):
        st.dataframe(
            residuals_data.style.format({
                'X': f'{{:.2f}} {unit_system}',
                'Y': f'{{:.2f}} {unit_system}',
                'Z_Measured': f'{{:.4f}} {unit_system}',
                'Z_Predicted': f'{{:.4f}} {unit_system}',
                'Residual': f'{{:.4f}} {unit_system}'
            }),
            hide_index=True,
            use_container_width=True
        )
        
        # Download residuals
        csv_residuals = residuals_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Residuals Data (CSV)",
            data=csv_residuals,
            file_name=f"residuals_analysis_{unit_system}.csv",
            mime="text/csv"
        )
        
    # --- Section 6: Visualization ---
    st.header("🖼️ 6. 3D Visualization")
    
    # Create mesh for the fitted plane surface
    x_min, x_max = df_measured['X'].min(), df_measured['X'].max()
    y_min, y_max = df_measured['Y'].min(), df_measured['Y'].max()
    
    # Extend plane slightly beyond data range for better visualization
    x_margin = (x_max - x_min) * 0.1
    y_margin = (y_max - y_min) * 0.1
    
    x_range = np.linspace(x_min - x_margin, x_max + x_margin, 30)
    y_range = np.linspace(y_min - y_margin, y_max + y_margin, 30)
    XX, YY = np.meshgrid(x_range, y_range)
    ZZ_plane = ideal_z_func(XX, YY)

    # Create the 3D plot
    fig = go.Figure()

    # 1. Fitted Plane (Surface Plot)
    fig.add_trace(go.Surface(
        x=XX, y=YY, z=ZZ_plane, 
        colorscale='Viridis', 
        opacity=0.6,
        name='Ideal Plane',
        showscale=False,
        hovertemplate='X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.4f}<extra>Ideal Plane</extra>'
    ))

    # 2. Measured Data Points (Scatter Plot)
    fig.add_trace(go.Scatter3d(
        x=df_measured['X'], 
        y=df_measured['Y'], 
        z=df_measured['Z'],
        mode='markers',
        marker=dict(
            size=6, 
            color=residuals_data['Residual'],
            colorscale='RdYlGn_r',
            showscale=True,
            colorbar=dict(title=f"Residual<br>({unit_system})", x=1.1),
            line=dict(color='black', width=0.5)
        ),
        name='Measured Points',
        hovertemplate='X: %{x:.2f}<br>Y: %{y:.2f}<br>Z: %{z:.4f}<br>Residual: %{marker.color:.4f}<extra>Measured</extra>'
    ))
    
    # 3. Residual vectors (optional)
    if show_residuals:
        for idx, row in residuals_data.iterrows():
            fig.add_trace(go.Scatter3d(
                x=[row['X'], row['X']],
                y=[row['Y'], row['Y']],
                z=[row['Z_Measured'], row['Z_Predicted']],
                mode='lines',
                line=dict(color='gray', width=2, dash='dot'),
                showlegend=False,
                hoverinfo='skip'
            ))

    # 4. Support Locations on the Ideal Plane (Scatter Plot)
    support_z_ideal = df_results['Z_Ideal'].values
    fig.add_trace(go.Scatter3d(
        x=df_supports['X'], 
        y=df_supports['Y'], 
        z=support_z_ideal,
        mode='markers+text',
        marker=dict(size=10, color='blue', symbol='square', line=dict(color='darkblue', width=2)),
        text=df_supports['Support ID'],
        textposition="top center",
        textfont=dict(size=12, color='blue'),
        name='Support Locations (Ideal Z)',
        hovertemplate='%{text}<br>X: %{x:.2f}<br>Y: %{y:.2f}<br>Z_ideal: %{z:.4f}<extra>Support</extra>'
    ))

    # Configure layout
    fig.update_layout(
        scene=dict(
            xaxis_title=f'X-coordinate ({unit_system})',
            yaxis_title=f'Y-coordinate ({unit_system})',
            zaxis_title=f'Z-height ({unit_system})',
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.3)
            )
        ),
        margin=dict(l=0, r=0, b=0, t=40),
        height=700,
        title=dict(
            text=f"3D Plane Fit Visualization - R² = {stats_output['R²']:.4f}",
            x=0.5,
            xanchor='center'
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.8)"
        )
    )

    st.plotly_chart(fig, use_container_width=True)
    
    # --- Additional Statistics Visualization ---
    st.subheader("📈 Residual Distribution")
    
    col_hist1, col_hist2 = st.columns(2)
    
    with col_hist1:
        # Histogram of residuals
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=residuals_data['Residual'],
            nbinsx=20,
            name='Residuals',
            marker_color='steelblue'
        ))
        fig_hist.update_layout(
            title="Residual Distribution",
            xaxis_title=f"Residual ({unit_system})",
            yaxis_title="Frequency",
            showlegend=False,
            height=400
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col_hist2:
        # Q-Q plot approximation (residuals vs normal distribution)
        sorted_residuals = np.sort(residuals_data['Residual'])
        n = len(sorted_residuals)
        theoretical_quantiles = np.linspace(-3, 3, n)
        
        fig_qq = go.Figure()
        fig_qq.add_trace(go.Scatter(
            x=theoretical_quantiles,
            y=sorted_residuals,
            mode='markers',
            name='Residuals',
            marker=dict(color='steelblue')
        ))
        # Add reference line
        fig_qq.add_trace(go.Scatter(
            x=[-3, 3],
            y=[-3*stats_output['Std Error'], 3*stats_output['Std Error']],
            mode='lines',
            name='Normal',
            line=dict(color='red', dash='dash')
        ))
        fig_qq.update_layout(
            title="Q-Q Plot (Residuals vs Normal)",
            xaxis_title="Theoretical Quantiles",
            yaxis_title=f"Sample Quantiles ({unit_system})",
            height=400
        )
        st.plotly_chart(fig_qq, use_container_width=True)

# --- Usage Instructions ---
st.markdown("---")
st.markdown(f"""
## 📝 Usage Instructions

### Input Data
1.  **Enter Measured Data:** You now have two options:
    * **Upload:** Use the **'Upload a CSV or Excel file'** option to load `.csv`, `.txt`, `.xlsx`, or `.xls` files. For Excel, the data must be in the **first sheet** and in the **first three columns (X, Y, Z)**.
    * **Paste/Edit:** Use the text area to paste or edit delimited data.
2.  **Define Support Locations:** In the **'Four Fixed Support Locations'** section, modify the X and Y coordinates for the four support positions (S1-S4).

### Calculation
3.  **Click 'Calculate':** Press the **'🔬 Calculate Plane and Shims'** button to run the analysis.

---
### **Note on Excel Input:**

* **Dependency:** This code now requires the `openpyxl` library for Excel files. If you get an error, run `pip install openpyxl` in your environment.
* **Format:** The system assumes X, Y, Z data are in the first three columns of the first sheet, with no headers. If your Excel file has headers, the system will read the headers as the first data point.

""")

# Footer
st.markdown("---")
st.caption("3D MLR Plane & Shim Calculator | Developed for Precision Alignment Applications | SLRI Accelerator Physics Division")
