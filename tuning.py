import json
from pathlib import Path
import numpy as np
from typing import Dict, Any, List, Tuple

class Pwl2d:
    def __init__(self, points : List[float]):
        """
        Initialize a 2D piecewise linear function from a list of points. The points come in groups ot three,
        representing a colour temperature and a pair of red and blue values.
        """
        self.ct = np.array(points[0::3])
        self.r = np.array(points[1::3])
        self.b = np.array(points[2::3])

    def eval(self, ct : float) -> np.ndarray:
        """
        Evaluate the function at a given colour temperature.
        """
        return np.array([np.interp(ct, self.ct, self.r), np.interp(ct, self.ct, self.b)])

    def invert(self, rb : np.ndarray) -> float:
        """
        Invert the function to find the colour temperature for a given pair of r and b values.
        """
        # OK, this isn't precise, but should be close enough.
        ct_r = np.interp(rb[0], self.r[::-1], self.ct[::-1])  # r goes down as ct goes up
        ct_b = np.interp(rb[1], self.b, self.ct)
        return (ct_r + ct_b) / 2


class Tuning:
    # Predefined values that map to JSON camera tuning files
    CAMERA_MODELS = ["ov5647", "imx219", "imx477", "imx708", "imx296", "imx500"]

    def __init__(self, config_path: str):
        """
        Initialize Tuning object by loading a JSON camera tuning file.
        If config_path contains one of a predefined set of camera models, loads <model>.json.

        Args:
            config_path (str): Path name from which to deduce the camera model
        """
        self.model = None

        # Check if the config_path contains any of the predefined values
        for model in self.CAMERA_MODELS:
            if model in config_path.lower():
                self.model = model
                break

        if not self.model:
            raise ValueError(f"No camera model recognised: {config_path}")

        config_file = Path(f"{model}.json")

        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file {config_file} not found")

        with open(config_file, 'r') as f:
            self.config: Dict[str, Any] = json.load(f)

        self.ct_curve = Pwl2d(self.get_algorithm("awb")["ct_curve"])

    def get_algorithm(self, name: str) -> Dict[str, Any]:
        """
        Get algorithm configuration by name.
        Searches the 'algorithms' list for a dictionary with a key that ends with the given name.
        
        Args:
            name (str): Name of the algorithm to find
            
        Returns:
            Dict[str, Any]: The algorithm configuration dictionary
            
        Raises:
            KeyError: If the algorithm is not found
        """
        if "algorithms" not in self.config:
            raise KeyError("No 'algorithms' section found in configuration")
            
        algorithms = self.config["algorithms"]
        for algorithm in algorithms:
            for key, value in algorithm.items():
                if key.endswith(f".{name}"):
                    return value
                    
        raise KeyError(f"Algorithm '{name}' not found in configuration")

    def get_black_level(self, bits : int = 16) -> int:
        """
        Get the black level for the camera.

        Args:
            bits (int): Number of bits in the final black level output value

        Returns:
            int: The black level
        """
        # The value in the file is always in 16 bits.
        return self.get_algorithm("black_level")["black_level"] >> (16 - bits)
    
    def get_colour_gains(self, colour_temp: float) -> np.ndarray:
        """
        Get the colour gains for a given colour temperature.
        """
        return self.ct_curve.eval(colour_temp)
    
    def get_colour_temp(self, rb : np.ndarray) -> float:
        """
        Get the colour temperature for a given pair of red and blue values.
        """
        return self.ct_curve.invert(rb)

    def get_lsc_tables(self, colour_temp: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get LSC tables for a given colour temperature.

        Args:
            colour_temp (float): Colour temperature in Kelvin

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: The LSC tables for the R, G, and B channels
        """
        lsc_config = self.get_algorithm("alsc")

        def interpolate_table(colour_temp: float, tables) -> np.ndarray:
            """
            Interpolate a table for a given colour temperature.
            """
            if colour_temp <= tables[0]["ct"]:
                return np.array(tables[0]["table"]).reshape(32, 32)
            elif colour_temp >= tables[-1]["ct"]:
                return np.array(tables[-1]["table"]).reshape(32, 32)

            # Find the two tables that bracket the given colour temperature
            for i in range(len(tables) - 1):
                if tables[i]["ct"] <= colour_temp and tables[i + 1]["ct"] >= colour_temp:
                    alpha = (colour_temp - tables[i]["ct"]) / (tables[i + 1]["ct"] - tables[i]["ct"])
                    return alpha * np.array(tables[i + 1]["table"]).reshape(32, 32) + (1 - alpha) * np.array(tables[i]["table"]).reshape(32, 32)

            raise RuntimeError(f"Internal error: failed to interpolate LSC tables - should not happen")

        cr_table = interpolate_table(colour_temp, lsc_config["calibrations_Cr"])
        cb_table = interpolate_table(colour_temp, lsc_config["calibrations_Cb"])
        luminance_table = np.array(lsc_config["luminance_lut"]).reshape(32, 32)
        luminance_strength = lsc_config.get("luminance_strength", 1.0)
        luminance_table = (luminance_table - 1.0) * luminance_strength + 1.0

        r_table = cr_table * luminance_table
        g_table = luminance_table
        b_table = cb_table * luminance_table

        return r_table / r_table.min(), g_table / g_table.min(), b_table / b_table.min()

    def get_gamma_curve(self) -> List[int]:
        """
        Get the gamma curve for the camera.
        """
        contrast_config = self.get_algorithm("contrast")
        return contrast_config["gamma_curve"]


if __name__ == "__main__":
    tuning = Tuning("ov5647_image.dng")

    print(tuning.get_lsc_tables(4500))

    print(tuning.get_black_level())

    colour_gains = tuning.get_colour_gains(4500)
    print("Colour gains for 4500K: ", colour_gains)

    colour_temp = tuning.get_colour_temp(colour_gains)
    print("Colour temperature for these colour gains: ", colour_temp)
