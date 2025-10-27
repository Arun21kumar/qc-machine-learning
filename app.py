from flask import Flask, render_template, request, jsonify, send_file
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import numpy as np
import time
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
from qiskit.quantum_info import Statevector

app = Flask(__name__)

# Utility functions

def generate_dataset(n_samples, noise, factor, test_size=0.25):
    X, y = make_circles(n_samples=n_samples, factor=factor, noise=noise, random_state=7)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_test_s, y_train, y_test, scaler

def compute_statevectors(X, feature_map):
    states = []
    for x in X:
        bound = feature_map.assign_parameters(x.tolist())
        sv = Statevector.from_instruction(bound)
        states.append(np.asarray(sv))
    return np.vstack(states)

def fidelity_kernel(states_A, states_B):
    return np.abs(states_A @ states_B.conjugate().T) ** 2

def center_kernel(K):
    n = K.shape[0]
    one_n = np.ones((n, n)) / n
    return K - one_n @ K - K @ one_n + one_n @ K @ one_n

@app.route('/')
def index():
    return render_template('index.html')

def plot_decision_boundary(model, X, y, scaler=None, title="SVM Decision Boundary"):
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 140),
        np.linspace(y_min, y_max, 140),
    )
    mesh = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(scaler.transform(mesh)) if scaler else model.predict(mesh)
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(5, 4))
    plt.contourf(xx, yy, Z, levels=24, cmap=ListedColormap(["#e0e7ff", "#fee2e2"]), alpha=0.7)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(["#2563eb", "#dc2626"]), edgecolors="k", s=38)
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return buf

@app.route('/api/run_classical', methods=['POST'])
def run_classical():
    data = request.json
    n_samples = int(data.get('n_samples', 200))
    noise = float(data.get('noise', 0.1))
    factor = float(data.get('factor', 0.5))
    X_train, X_test, y_train, y_test, scaler = generate_dataset(n_samples, noise, factor)
    results = []
    images = []
    for name, model in {
        'Linear SVM': SVC(kernel='linear'),
        'RBF SVM': SVC(kernel='rbf', gamma='scale'),
    }.items():
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0
        acc = model.score(X_test, y_test)
        results.append({'name': name, 'accuracy': acc, 'train_time': train_time})
        # Save image for each model
        img_id = f"classical_{name.replace(' ', '_').lower()}"
        buf = plot_decision_boundary(model, X_test, y_test, scaler, f"{name} Decision Boundary")
        images.append({'id': img_id})
        buf.seek(0)
        with open(f"static/{img_id}.png", "wb") as f:
            f.write(buf.read())
    return jsonify({'results': results, 'images': images})

def plot_quantum_boundary(model, X, y, scaler, fmap, train_states, title="Quantum SVM Decision Boundary"):
    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 140),
        np.linspace(y_min, y_max, 140),
    )
    mesh = np.c_[xx.ravel(), yy.ravel()]
    mesh_scaled = scaler.transform(mesh)
    mesh_states = compute_statevectors(mesh_scaled, fmap)
    k_mesh = fidelity_kernel(mesh_states, train_states)
    Z = model.predict(k_mesh)
    Z = Z.reshape(xx.shape)
    plt.figure(figsize=(5, 4))
    plt.contourf(xx, yy, Z, levels=24, cmap=ListedColormap(["#e0e7ff", "#fee2e2"]), alpha=0.7)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(["#2563eb", "#dc2626"]), edgecolors="k", s=38)
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close()
    buf.seek(0)
    return buf

@app.route('/api/run_quantum', methods=['POST'])
def run_quantum():
    data = request.json
    n_samples = int(data.get('n_samples', 200))
    noise = float(data.get('noise', 0.1))
    factor = float(data.get('factor', 0.5))
    X_train, X_test, y_train, y_test, scaler = generate_dataset(n_samples, noise, factor)
    candidate_feature_maps = []
    zz_reps = [2, 3, 4, 5, 6]
    pauli_reps = [2, 3, 4]
    pauli_sets = [
        ['Z', 'X'],
        ['Z', 'X', 'ZZ'],
        ['Z', 'X', 'ZZ', 'ZX'],
        ['Z', 'X', 'ZZ', 'XX']
    ]
    for reps in zz_reps:
        for ent in ['linear', 'full']:
            candidate_feature_maps.append((f'ZZ(reps={reps},ent={ent})', ZZFeatureMap(2, reps=reps, entanglement=ent)))
    for reps in pauli_reps:
        for ent in ['linear', 'full']:
            for paulis in pauli_sets:
                candidate_feature_maps.append((f'Pauli(reps={reps},ent={ent},paulis={"".join(paulis)})', PauliFeatureMap(feature_dimension=2, reps=reps, paulis=paulis, entanglement=ent)))
    best = None
    best_acc = -1.0
    best_train_time = None
    best_img_id = None
    for name, fmap in candidate_feature_maps:
        t0 = time.perf_counter()
        train_states = compute_statevectors(X_train, fmap)
        test_states = compute_statevectors(X_test, fmap)
        k_train = fidelity_kernel(train_states, train_states)
        k_test = fidelity_kernel(test_states, train_states)
        k_train_c = center_kernel(k_train)
        k_test_c = k_test - k_test.mean(axis=1, keepdims=True) - k_train.mean(axis=0, keepdims=True) + k_train.mean()
        q_model = SVC(kernel='precomputed')
        q_model.fit(k_train_c, y_train)
        train_time = time.perf_counter() - t0
        acc = q_model.score(k_test_c, y_test)
        if acc > best_acc:
            best_acc = acc
            best = {'name': name, 'accuracy': acc, 'train_time': train_time}
            # Save quantum image
            img_id = f"quantum_{name.replace(' ', '_').replace('(','').replace(')','').replace(',','_').replace('=','_').replace(':','_').replace('"','').replace("'","").lower()}"
            buf = plot_quantum_boundary(q_model, X_test, y_test, scaler, fmap, train_states, f"{name} Decision Boundary")
            buf.seek(0)
            with open(f"static/{img_id}.png", "wb") as f:
                f.write(buf.read())
            best_img_id = img_id
    return jsonify({'result': best, 'image': {'id': best_img_id}})

if __name__ == '__main__':
    app.run(debug=True)
