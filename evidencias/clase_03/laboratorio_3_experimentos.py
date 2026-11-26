"""Experimentos reproducibles de la clase 3 de SIAE-ML."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from base import (
    SEED, DecisionTreeClassifier, PCA, RandomForestClassifier, StandardScaler,
    accuracy_score, datos_clasificacion, datos_segmentacion, train_test_split,
)

def main():
    X, y = datos_clasificacion()
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"Semilla {SEED} | entrenamiento {len(ytr)} | prueba {len(yte)}")
    print("Importancias en orden:", ", ".join(X.columns))
    print("Modelo | parámetro | accuracy entrenamiento | accuracy prueba | importancias")
    for depth in (2, 4, 8):
        model = DecisionTreeClassifier(max_depth=depth, random_state=SEED)
        report("Arbol", depth, model, Xtr, Xte, ytr, yte)
    for count in (30, 100, 200):
        model = RandomForestClassifier(n_estimators=count, random_state=SEED)
        report("Bosque", count, model, Xtr, Xte, ytr, yte)
    scaled = StandardScaler().fit_transform(datos_segmentacion())
    for n in (2, 1):
        pca = PCA(n_components=n)
        coords = pca.fit_transform(scaled)
        variance = ", ".join(f"{v:.4%}" for v in pca.explained_variance_ratio_)
        print(f"PCA {n} | forma {coords.shape} | varianza {variance}")

def report(name, parameter, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    train = accuracy_score(ytr, model.predict(Xtr))
    test = accuracy_score(yte, model.predict(Xte))
    importance = ", ".join(f"{v:.6f}" for v in model.feature_importances_)
    print(f"{name} | {parameter} | {train:.4f} | {test:.4f} | {importance}")

if __name__ == "__main__":
    main()
