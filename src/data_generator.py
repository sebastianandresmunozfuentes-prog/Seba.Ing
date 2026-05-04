import pandas as pd
import numpy as np

def generate_mock_data(n_socios=500):
    np.random.seed(42)

    industrias = ['Tecnología', 'Manufactura', 'Servicios', 'Retail', 'Salud']

    data = {
        'ID_Socio': [f'SOCIO_{str(i).zfill(4)}' for i in range(1, n_socios + 1)],
        'Industria': np.random.choice(industrias, n_socios),
        'Antiguedad_Anios': np.random.randint(1, 20, n_socios),
        'Facturacion_Anual_M': np.random.lognormal(mean=2, sigma=1, size=n_socios), # Distribución asimétrica
        'Asistencias_Eventos': np.random.poisson(lam=5, size=n_socios),
        'Participacion_Comites': np.random.randint(0, 4, n_socios),
        'Costo_Servicio': np.random.normal(loc=1000, scale=200, size=n_socios).clip(min=100)
    }

    df = pd.DataFrame(data)

    # Añadir algunos outliers en Facturacion
    df.loc[np.random.choice(df.index, 5, replace=False), 'Facturacion_Anual_M'] = np.random.uniform(200, 500, 5)

    return df

if __name__ == "__main__":
    df = generate_mock_data()
    df.to_csv("datos_socios.csv", index=False)
    print("Datos mock generados en datos_socios.csv")
