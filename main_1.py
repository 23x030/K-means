import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.spatial import ConvexHull
import alphashape  # pip install alphashape
from matplotlib.path import Path
import os
import time

# =============================================================================
# CORE FUNCTIONS (ORIGINAL + DYNAMIC 50%)
# =============================================================================

def find_optimal_k(X, min_k=2, max_k_factor=0.1):
    """Find optimal k using silhouette score (EXACTLY from your paper)."""
    n = X.shape[0]
    max_k = min(int(np.log10(n)) + 1, 10, int(max_k_factor * n))
    max_k = max(min_k, max_k)
    best_k, best_score = min_k, -1
    
    print(f"  🔍 Testing k=2 to k_max={max_k} (n={n})")
    for k in range(min_k, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        if score > best_score:
            best_score = score
            best_k = k
    print(f"  ✅ Optimal k: {best_k} (silhouette: {best_score:.4f})")
    return best_k

def get_bezier_points(p0, p1, p2, num_points=20):
    """Quadratic Bezier curve: B(t) = (1-t)^2 P0 + 2t(1-t)P1 + t^2 P2."""
    t = np.linspace(0, 1, num_points)
    term1 = ((1 - t) ** 2)[:, np.newaxis] * p0
    term2 = (2 * (1 - t) * t)[:, np.newaxis] * p1
    term3 = (t ** 2)[:, np.newaxis] * p2
    curve = term1 + term2 + term3
    return curve

def ray_casting_inside(point, boundary_points):
    """Ray-casting algorithm for point-in-polygon test."""
    poly_path = Path(boundary_points)
    return poly_path.contains_point(point)

def get_boundary(Xc, hull_type='convex', alpha=0.1):
    """Extract boundary: ConvexHull or AlphaHull."""
    if hull_type == 'alpha':
        alpha_shape = alphashape.alphashape(Xc, alpha)
        if alpha_shape.geom_type == 'Polygon':
            boundary = np.array(alpha_shape.exterior.coords[:-1])
        else:
            boundary = Xc
    else:  # convex
        hull = ConvexHull(Xc)
        boundary = Xc[hull.vertices]
    return boundary

def get_centroid(Xc):
    """Density K-Means centroid (mean of cluster centers)."""
    k_opt = find_optimal_k(Xc)
    kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
    kmeans.fit(Xc)
    return kmeans.cluster_centers_.mean(axis=0)

# =============================================================================
# 5 AUGMENTATION METHODS (50% OF CLASS SIZE)
# =============================================================================

def generate_bezier_convex(Xc, num_synthetic, class_size):
    """Method 1: Bezier-Convex (Adjacent boundary edges)."""
    target_synthetic = int(class_size * 0.5)  # 50% of ORIGINAL class size
    print(f"    📐 Generating Bezier-Convex samples... (target: {target_synthetic})")
    centroid = get_centroid(Xc)
    boundary = get_boundary(Xc, 'convex')
    synthetic = []
    
    while len(synthetic) < target_synthetic:
        i = np.random.randint(len(boundary))
        p0 = boundary[i]
        p2 = boundary[(i + 1) % len(boundary)]
        p1 = 0.5 * (p0 + p2)
        bezier_pts = get_bezier_points(p0, p1, p2)
        bt = bezier_pts[np.random.randint(len(bezier_pts))]
        st = centroid + 0.7 * (bt - centroid)
        if ray_casting_inside(st, boundary):
            synthetic.append(st)
    return np.array(synthetic)

def generate_bezier_alpha(Xc, num_synthetic, class_size):
    """Method 2: Bezier-Alpha (Alpha hull boundaries)."""
    target_synthetic = int(class_size * 0.5)
    print(f"    📐 Generating Bezier-Alpha samples... (target: {target_synthetic})")
    centroid = get_centroid(Xc)
    boundary = get_boundary(Xc, 'alpha', 0.1)
    synthetic = []
    
    while len(synthetic) < target_synthetic:
        i = np.random.randint(len(boundary))
        p0 = boundary[i]
        p2 = boundary[(i + 1) % len(boundary)]
        p1 = 0.5 * (p0 + p2)
        bezier_pts = get_bezier_points(p0, p1, p2)
        bt = bezier_pts[np.random.randint(len(bezier_pts))]
        st = centroid + 0.7 * (bt - centroid)
        if ray_casting_inside(st, boundary):
            synthetic.append(st)
    return np.array(synthetic)

def generate_gaussian_shell(Xc, num_synthetic, class_size):
    """Method 3: Gaussian Shell (Polar sampling around centroid)."""
    target_synthetic = int(class_size * 0.5)
    print(f"    🌐 Generating Gaussian Shell samples... (target: {target_synthetic})")
    centroid = get_centroid(Xc)
    hull = ConvexHull(Xc)
    rhull = np.max(np.linalg.norm(Xc[hull.vertices] - centroid, axis=1))
    boundary = Xc[hull.vertices]
    
    attempts = 0
    synthetic = []
    while len(synthetic) < target_synthetic and attempts < target_synthetic * 5:
        theta = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(0, 0.7 * rhull)
        st = centroid + np.array([r * np.cos(theta), r * np.sin(theta)])
        if ray_casting_inside(st, boundary):
            synthetic.append(st)
        attempts += 1
    return np.array(synthetic)

def generate_bezier_chord(Xc, num_synthetic, class_size):
    """Method 4: Bezier Chord (Non-adjacent boundary chords)."""
    target_synthetic = int(class_size * 0.5)
    print(f"    🎸 Generating Bezier Chord samples... (target: {target_synthetic})")
    centroid = get_centroid(Xc)
    boundary = get_boundary(Xc, 'convex')
    n_boundary = len(boundary)
    synthetic = []
    
    while len(synthetic) < target_synthetic:
        i = np.random.randint(n_boundary)
        j = np.random.randint(n_boundary)
        if abs(i - j) <= 1 or abs(i - j) >= n_boundary - 1:
            continue
        p0 = boundary[i]
        p2 = boundary[j]
        p1 = 0.5 * (p0 + p2)
        bezier_pts = get_bezier_points(p0, p1, p2)
        bt = bezier_pts[np.random.randint(len(bezier_pts))]
        st = centroid + 0.7 * (bt - centroid)
        if ray_casting_inside(st, boundary):
            synthetic.append(st)
    return np.array(synthetic)

def generate_linear_contraction(Xc, num_synthetic, class_size):
    """Method 5: Boundary-to-Centroid Linear Contraction."""
    target_synthetic = int(class_size * 0.5)
    print(f"    ➡️ Generating Linear Contraction samples... (target: {target_synthetic})")
    centroid = get_centroid(Xc)
    boundary = get_boundary(Xc, 'convex')
    t_values = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    candidates = []
    
    for b in boundary:
        for t in t_values:
            s = (1 - t) * b + t * centroid
            candidates.append(s)
    
    candidates = np.array(candidates)
    boundary_path = Path(boundary)
    valid_mask = np.array([boundary_path.contains_point(c) for c in candidates])
    valid_synthetic = candidates[valid_mask]
    
    if len(valid_synthetic) >= target_synthetic:
        indices = np.random.choice(len(valid_synthetic), target_synthetic, replace=False)
        return valid_synthetic[indices]
    else:
        return np.tile(valid_synthetic, (target_synthetic // len(valid_synthetic) + 1, 1))[:target_synthetic]

# =============================================================================
# MAIN PIPELINE & EVALUATION (DYNAMIC 50%)
# =============================================================================

def augment_class(Xc, method='bezier_convex', class_size=None, **kwargs):
    """Unified class augmentation with dynamic 50% sizing."""
    methods = {
        'bezier_convex': generate_bezier_convex,
        'bezier_alpha': generate_bezier_alpha,
        'gaussian_shell': generate_gaussian_shell,
        'bezier_chord': generate_bezier_chord,
        'linear_contraction': generate_linear_contraction,
    }
    return methods[method.lower()](Xc, None, class_size, **kwargs)

def main_augmentation_pipeline(df, class_col='class', feature_cols=None, 
                              method='bezier_convex', hull_type='convex', alpha=0.1, **kwargs):
    """Core augmentation pipeline - 50% PER CLASS after cluster analysis."""
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col != class_col]
    X = df[feature_cols].values
    y = df[class_col].values
    
    augmented_data = []
    augmented_labels = []
    
    for c in np.unique(y):
        print(f"  Processing class {c} (n={np.sum(y==c)})")
        mask = y == c
        Xc = X[mask]
        class_size = len(Xc)
        
        if class_size < 3:
            print(f"    ⚠️ Skipping small class {c}")
            augmented_data.append(Xc)
            augmented_labels.extend([c] * class_size)
            continue
        
        # DYNAMIC: 50% of ORIGINAL class size
        print(f"    🔍 Class {c} best clusters analyzed - generating {int(class_size*0.5)} synthetic samples")
        S_valid = augment_class(Xc, method, class_size=class_size, **kwargs)
        
        print(f"    ✅ Generated {len(S_valid)} synthetic samples for class {c}")
        augmented_data.extend([Xc, S_valid])
        augmented_labels.extend([c] * class_size + [c] * len(S_valid))
    
    X_aug = np.vstack(augmented_data)
    aug_df = pd.DataFrame(X_aug, columns=feature_cols)
    aug_df[class_col] = augmented_labels
    return aug_df

def evaluate_and_print(df, class_col, feature_cols, dataset_name="Dataset"):
    """Compute and display all metrics."""
    X = df[feature_cols].values
    total_samples = len(X)
    
    print(f"\n📊 {dataset_name}")
    print(f"   Total samples: {total_samples}")
    print(f"   Features: {X.shape[1]}")
    
    k_opt = find_optimal_k(X)
    kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    
    print(f"   🎯 Optimal k: {k_opt}")
    print(f"   📈 Silhouette Score: {sil:.4f}")
    print(f"   📉 Davies-Bouldin: {db:.4f}")
    print(f"   ✅ COMPLETE ✅")
    
    return sil, db, k_opt, total_samples

# =============================================================================
# COMPLETE ANALYSIS WITH SCREEN OUTPUT
# =============================================================================

def run_complete_analysis(df, class_col='class', feature_cols=None, save_dir='results'):
    """Run ALL 5 methods + display results on screen."""
    if feature_cols is None:
        feature_cols = [col for col in df.columns if col != class_col]
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("="*100)
    print("🚀 GEOMETRIC DATA AUGMENTATION FRAMEWORK - DYNAMIC 50% ANALYSIS")
    print("="*100)
    
    # 1. Original dataset
    print("\n1️⃣ ORIGINAL DATASET")
    orig_sil, orig_db, orig_k, orig_n = evaluate_and_print(df, class_col, feature_cols, "ORIGINAL")
    
    # 2. All 5 methods
    methods = ['bezier_convex', 'bezier_alpha', 'gaussian_shell', 'bezier_chord', 'linear_contraction']
    results = []
    
    for i, method in enumerate(methods, 2):
        print(f"\n{i+1}️⃣ METHOD: {method.upper()}")
        print("-" * 60)
        
        aug_df = main_augmentation_pipeline(df, class_col, feature_cols, method)
        
        # Save dataset
        filename = f"{method}_50pct_aug.csv"
        filepath = os.path.join(save_dir, filename)
        aug_df.to_csv(filepath, index=False)
        
        sil, db, k, n = evaluate_and_print(aug_df, class_col, feature_cols, f"{method.upper()}")
        results.append({
            'Method': method.replace('_', ' ').title(),
            'Orig_Samples': orig_n,
            'Synth_Samples': n - orig_n,
            'Total': n,
            'k': k,
            'Silhouette': sil,
            'DB_Index': db,
            'File': filename
        })
        
        print(f"   💾 Saved: {filepath}")
    
    # 3. FINAL COMPARISON TABLE
    print("\n" + "="*100)
    print("🏆 FINAL COMPARISON TABLE (50% PER CLASS)")
    print("="*100)
    summary_df = pd.DataFrame(results)
    summary_df = summary_df.round({'Silhouette': 4, 'DB_Index': 4})
    print(summary_df.to_string(index=False))
    
    # 4. RANKING
    print("\n📊 RANKING BY SILHOUETTE SCORE (HIGHER = BETTER)")
    ranked = summary_df.sort_values('Silhouette', ascending=False)
    for i, (_, row) in enumerate(ranked.iterrows(), 1):
        print(f"{i}. {row['Method']:20s} | Sil: {row['Silhouette']:6.4f} | Synth: {row['Synth_Samples']:4d}")
    
    print("\n🎉 DYNAMIC 50% ANALYSIS COMPLETE! Check 'results/' folder for CSV files.")
    return results, summary_df

# =============================================================================
# RUN DEMO
# =============================================================================

if __name__ == "__main__":
    print("Loading demo imbalanced dataset...")
    np.random.seed(42)
    
    # Create imbalanced demo data (like KEEL datasets)
    n1, n2, n3 = 200, 50, 30
    class0 = np.random.randn(n1, 2) * [1, 1] + [0, 0]
    class1 = np.random.randn(n2, 2) * [0.5, 0.5] + [4, 4]
    class2 = np.random.randn(n3, 2) * [0.3, 0.3] + [2, 6]
    
    demo_df = pd.DataFrame(np.vstack([class0, class1, class2]))
    demo_df.columns = ['feature1', 'feature2']
    demo_df['class'] = [0]*n1 + [1]*n2 + [2]*n3
    
    print(f"Demo dataset: {demo_df.shape} (imbalanced: {n1},{n2},{n3})")
    print(demo_df['class'].value_counts())
    
    # RUN COMPLETE ANALYSIS
    results, summary = run_complete_analysis(
        demo_df, 
        class_col='class', 
        save_dir='augmentation_results_50pct'
    )
