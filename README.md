# Radiation Therapy Dose Distribution Simulator

An interactive, scientific simulator designed to visualize radiation dose distributions in a tissue phantom. This tool uses a composite physics model to simulate how high-energy beams penetrate different tissue types, providing real-time heatmaps, isodose contours, and dose profiles.

## 🚀 How the Project Works

### 1. Physics Engine (Backend)
The core simulation is powered by **Python** and **NumPy**. When you adjust a slider or toggle a beam, the following happens:
- **Composite Dose Equation**: For every pixel (voxel) in the 200x200 grid, the simulator calculates:
  $$D(r, x) = D_0 \cdot \frac{1}{r^2} \cdot e^{-\mu x}$$
  - $D_0$: Source energy normalization constant.
  - $1/r^2$: **Inverse Square Law**, modeling the geometric spread of the beam.
  - $e^{-\mu x}$: **Exponential Attenuation**, modeling how tissue absorbs energy.
- **Ray Marching**: The simulation divides the path from the source to each voxel into 30 steps. It checks the tissue type at each step (Upper Half vs. Lower Half) to calculate the cumulative attenuation ($\mu$).
- **Singularity Resolution**: To prevent "infinite" dose spikes at the beam entry point, the distance $r$ is effectively capped at 2.0 cm. This ensures the relative dose heatmap is normalized correctly for visualization.

### 2. Interactive Visualization (Frontend)
- **2D Heatmap**: Renders the dose distribution on an HTML5 Canvas.
- **Isodose Contours**: Automatically draws dashed lines at 30%, 50%, 70%, and 90% dose levels. This helps identify the "Target Volume" vs. "Organ at Risk" (OAR) exposure.
- **Live Charts**: 
  - **Depth-Dose Curve**: Shows how dose drops as it goes deeper into the body.
  - **Lateral Profile**: Shows the width and penumbra of the beam at a 10cm depth.

---

## 🎓 Viva Questions & Answers

### Q1: What is the Inverse Square Law in this context?
**A:** It states that the intensity of the radiation beam decreases with the square of the distance from the source. In our code, we use $1/r^2$. It is the primary reason why dose drops so rapidly near the source.

### Q2: Why did we use Ray Marching in the simulation?
**A:** Ray marching allows us to handle **heterogeneous tissues**. Because the phantom is split into different layers (Soft Tissue, Lung, Bone), we can't use a single $\mu$ value. We "march" along the beam path to see exactly how much of each tissue type the beam passed through.

### Q3: What is the significance of the Isodose Contours?
**A:** Isodose contours are lines connecting points of equal dose. In clinical radiotherapy, they are used to ensure the tumor receives the 95-100% prescribed dose while keeping critical organs (like the spinal cord or lungs) below a dangerous threshold (e.g., <30%).

### Q4: How does tissue density ($\mu$) affect the depth-dose curve?
**A:** A higher $\mu$ (like Bone, $\mu \approx 0.12$) causes the dose to drop much faster with depth due to higher absorption. A lower $\mu$ (like Lung, $\mu \approx 0.02$) allows the radiation to penetrate much deeper.

### Q5: Why is NumPy used for the calculations instead of standard Python loops?
**A:** Efficiency. Standard Python loops for a 200x200 grid (40,000 voxels) and 30 ray steps would be very slow. NumPy uses **vectorization**, performing the math on entire arrays at once using optimized C-code, making the simulation nearly instantaneous.

### Q6: What does "Normalization to Grid Maximum" mean?
**A:** It means we find the highest dose value in the entire phantom and set it as 100%. All other points are then calculated as a percentage of that maximum. This is the standard way "Relative Dosimetry" is performed in hospitals.

---

## 🛠 Setup & Installation

1. Ensure you have Python installed.
2. Install dependencies:
   ```bash
   pip install flask numpy
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Open your browser to `http://127.0.0.1:5000`.
# radiationtherapyproject
