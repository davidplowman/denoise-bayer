import rawpy
import numpy as np
from pathlib import Path
import cv2
import argparse

from tuning import Tuning

class Dng:
    def __init__(self, filename: str, tuning = None):
        """
        Initialize Dng object by loading a DNG file. Optionally, a Tuning object can be provided, otherwise it
        will be loaded from the DNG filename.

        Args:
            filename (str): Path to the DNG file
            tuning (Tuning): Tuning object for this camera
        """
        self.filename = Path(filename)
        if not self.filename.exists():
            raise FileNotFoundError(f"DNG file {filename} not found")

        self.raw = rawpy.imread(str(self.filename))
        self.raw_array = self.raw.raw_image_visible

        # Each pair holds the (x, y) offsets for the R, Gr, B and Gb channels respectively
        self.raw_offsets = [None, None, None, None]
        self.raw_offsets[self.raw.raw_pattern[0, 0]] = (0, 0)
        self.raw_offsets[self.raw.raw_pattern[0, 1]] = (0, 1)
        self.raw_offsets[self.raw.raw_pattern[1, 0]] = (1, 0)
        self.raw_offsets[self.raw.raw_pattern[1, 1]] = (1, 1)

        # Load the tuning file for this camera
        try:
            if tuning is None:
                self.tuning = Tuning(filename)
            elif isinstance(tuning, str):
                self.tuning = Tuning(tuning)
            else:
                self.tuning = tuning
        except Exception as e:
            print(f"Unable to load tuning file for {filename}")
            self.tuning = None

    def get_raw_array(self) -> np.ndarray:
        """
        Get the raw image data as a numpy array.

        Returns:
            np.ndarray: The raw image data
        """
        return self.raw_array

    def get_black_level(self) -> int:
        """
        Get the black level from the DNG file.

        Returns:
            int: The black level value
        """
        return self.raw.black_level_per_channel[0]  # Assuming same black level for all channels

    def get_white_level(self) -> int:
        """
        Get the white level from the DNG file.

        Returns:
            int: The white level value
        """
        return self.raw.white_level

    def get_bits(self) -> int:
        """
        Calculate the number of bits needed to represent the white level.

        Returns:
            int: Number of bits needed
        """
        white_level = self.get_white_level()
        return white_level.bit_length()

    def get_color_matrix(self) -> np.ndarray:
        """
        Get the color matrix from the DNG file.

        Returns:
            np.ndarray: The color matrix
        """
        return self.raw.color_matrix

    def get_camera_white_balance(self) -> np.ndarray:
        """
        Get the camera white balance coefficients.

        Returns:
            np.ndarray: The white balance coefficients
        """
        return self.raw.camera_whitebalance

    def close(self):
        """
        Close the rawpy object to free resources.
        """
        self.raw.close()
        self.raw_array = None
        self.raw = None
        self.raw_offsets = None
        self.tuning = None

    def dpc(self, extra: float = 0.25) -> None:
        """
        Apply simple DPC (Defective Pixel Correction) to the raw image.

        Args:
            extra (float): Allow slightly wider limits for pixel clipping (default is 0.25)
        """
        # We're going to ignore the two edge rows/columns, unless we see a need later.
        arrays = [
            self.raw_array[:-4, :-4],
            self.raw_array[:-4, 2:-2],
            self.raw_array[:-4, 4:],
            self.raw_array[2:-2, :-4],
            self.raw_array[2:-2, 4:],
            self.raw_array[4:, :-4],
            self.raw_array[4:, 2:-2],
            self.raw_array[4:, 4:],
        ]
        max_array = np.max(arrays, axis=0)
        min_array = np.min(arrays, axis=0)
        centre = self.raw_array[2:-2, 2:-2]
        # Clip central pixel to the min/max of the neighbours, plus a little "extra".
        max_array = max_array.astype(np.float32)
        min_array = min_array.astype(np.float32)
        diff = (max_array - min_array) * extra
        max_array += diff
        min_array -= diff
        centre = centre.astype(np.float32).clip(min_array, max_array)

        self.raw_array[2:-2, 2:-2] = centre.clip(0, self.get_white_level()).astype(np.uint16)

    def process(self, dpc=True, median_filter_passes=1):
        """
        Process the raw image data to generate a full RGB image.

        This method performs the following steps:
        1. Subtracts the black level from the raw image
        2. Estimates the color temperature from the camera white balance
        3. Applies lens shading correction (LSC) based on the estimated color temperature
        4. Uses rawpy to handle demosaicing and color conversion
        5. Applies gamma correction using the curve from the tuning file

        Args:
            dpc (bool): Whether to apply DPC (default is True)
            median_filter_passes (int): Number of post-demoaisc median filter passes (default is 1)

        Returns:
            np.ndarray: Processed RGB image as a 16-bit numpy array
        """
        if dpc:
            self.dpc()

        raw_image = self.get_raw_array().astype(np.float32)

        # Subtract the black level.
        raw_image -= self.get_black_level()
        raw_image = raw_image.clip(0, self.get_white_level())

        if self.tuning is None:
            print("No tuning file loaded - skipping lens shading correction")
        else:
            # Get the lens shading correction tables. First, we need to estimate the colour temperature.
            red_blue = 1.0 / np.array(self.get_camera_white_balance())[[0, 2]]
            colour_temp = self.tuning.get_colour_temp(red_blue)
            print("Colour temperature estimated to be:", colour_temp, "K")
            r_table, g_table, b_table = self.tuning.get_lsc_tables(colour_temp)

            # Apply the lens shading correction.
            w, h = raw_image.shape[1::-1]
            half_res = (w // 2, h // 2)
            lsc_tables = [r_table, g_table, b_table, g_table]
            for component in range(4):
                offsets = self.raw_offsets[component][0], self.raw_offsets[component][1]
                raw_image[offsets[0]::2, offsets[1]::2] *= cv2.resize(lsc_tables[component], half_res)

        # Put this back into the raw array, then we can get dcraw to finish the job (apart from gamma).
        backup = self.raw_array.copy()
        try:
            if self.tuning is None:
                gamma = (2.22, 4.5)
            else:
                gamma = (1.0, 1.0)
            self.raw_array[...] = raw_image.clip(0, self.get_white_level()).astype(np.uint16)
            raw_image = self.raw.postprocess(user_black=0,
                                            use_camera_wb=True,
                                            no_auto_bright=True,
                                            demosaic_algorithm=rawpy.DemosaicAlgorithm.DCB,
                                            median_filter_passes=median_filter_passes,
                                            gamma=gamma,
                                            output_bps=16)
        except Exception as e:
            print(f"Error processing image: {e}")
            raise e
        finally:
            self.raw_array[...] = backup

        # Apply gamma correction from the tuning file.
        if self.tuning is None:
            print("No tuning file loaded - standard gamma was used")
        else:
            gamma_curve = self.tuning.get_gamma_curve()
            gamma_x = np.array(gamma_curve[::2], dtype=float)
            gamma_y = np.array(gamma_curve[1::2], dtype=float)
            gamma_lut = np.interp(range(65536), gamma_x, gamma_y, right=65535).astype(np.uint16)
            raw_image[...] = gamma_lut[raw_image]

        return raw_image

    @staticmethod
    def save_rgb(filename: str, image: np.ndarray):
        """
        Save an RGB image to a file.

        Args:
            filename (str): Path to save the image
            image (np.ndarray): RGB image array to save (8 or 16-bit)
        """
        # Convert from RGB to BGR for OpenCV
        bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if filename.endswith(".jpg") and image.dtype == np.uint16:
            bgr_image = (bgr_image >> 8).astype(np.uint8)
        cv2.imwrite(filename, bgr_image)

    @staticmethod
    def load_rgb(filename: str) -> np.ndarray:
        """
        Load an RGB image from a file.

        Args:
            filename (str): Path to the image file

        Returns:
            np.ndarray: RGB image array (16-bit)
        """
        # Load and convert from BGR to RGB
        bgr_image = cv2.imread(filename, cv2.IMREAD_UNCHANGED)
        if bgr_image is None:
            raise FileNotFoundError(f"Image file {filename} not found")
        return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    def convert_BGGR(self, array):
        """
        Convert the raw array to BGGR order by performing horizontal and vertical flips.

        Also converts the BGGR array back to native Bayer order, the transform is the same.

        Returns:
            np.ndarray: Array of same shape, but (possibly flipped to be) in BGGR order
        """
        # 2 means "blue"
        if self.raw.raw_pattern[0, 0] == 2:
            return array  # already BGGR
        elif self.raw.raw_pattern[0, 1] == 2:
            return array[::, ::-1]  # need horizontal flip
        elif self.raw.raw_pattern[1, 0] == 2:
            return array[::-1, ::]  # need vertical flip
        elif self.raw.raw_pattern[1, 1] == 2:
            return array[::-1, ::-1]  # need vertical and horizontal flip
        else:
            raise ValueError("Invalid raw pattern")

    def get_gamma_luts(self):
        """
        Get the default gamma curve for the camera.

        Returns:
            np.ndarray: The default gamma curve
        """
        gamma_curve = [
                    0, 0,
                    1024, 5040,
                    2048, 9338,
                    3072, 12356,
                    4096, 15312,
                    5120, 18051,
                    6144, 20790,
                    7168, 23193,
                    8192, 25744,
                    9216, 27942,
                    10240, 30035,
                    11264, 32005,
                    12288, 33975,
                    13312, 35815,
                    14336, 37600,
                    15360, 39168,
                    16384, 40642,
                    18432, 43379,
                    20480, 45749,
                    22528, 47753,
                    24576, 49621,
                    26624, 51253,
                    28672, 52698,
                    30720, 53796,
                    32768, 54876,
                    36864, 57012,
                    40960, 58656,
                    45056, 59954,
                    49152, 61183,
                    53248, 62355,
                    57344, 63419,
                    61440, 64476,
                    65535, 65535
                ]
        gamma_x = np.array(gamma_curve[::2], dtype=float)
        gamma_y = np.array(gamma_curve[1::2], dtype=float)
        gamma_lut = np.interp(range(65536), gamma_x, gamma_y, right=65535).astype(np.uint16)
        inv_gamma_lut = np.interp(range(65536), gamma_y, gamma_x, right=65535).astype(np.uint16)

        return gamma_lut, inv_gamma_lut

    def get_bayer_ccm(self) -> np.ndarray:
        """
        Get the Bayer color matrix.

        Returns:
            np.ndarray: The Bayer color matrix
        """
        #ccm = self.get_color_matrix()
        ccm = np.array([[2, -1, 0], [-0.5, 2, -0.5], [0, -1, 2]])
        ccm = ccm[2::-1, 2::-1]  # Get 3x3 matrix with R and B swapped

        ccm_bayer = np.zeros((4, 4))

        ccm_bayer[0, 0] = ccm[0, 0]
        ccm_bayer[0, 1] = ccm_bayer[0, 2] = ccm[0, 1] / 2
        ccm_bayer[0, 3] = ccm[0, 2]
        ccm_bayer[1, 0] = ccm[1, 0]
        ccm_bayer[1, 1] = ccm[1, 1]
        ccm_bayer[1, 3] = ccm[1, 2]
        ccm_bayer[2, 0] = ccm[1, 0]
        ccm_bayer[2, 2] = ccm[1, 1]
        ccm_bayer[2, 3] = ccm[1, 2]
        ccm_bayer[3, 0] = ccm[2, 0]
        ccm_bayer[3, 1] = ccm_bayer[3, 2] = ccm[2, 1] / 2
        ccm_bayer[3, 3] = ccm[2, 2]

        return ccm_bayer

    def get_bayer_planes(self) -> np.ndarray:
        """
        Extract the four Bayer planes from the raw array in the order B, Gb, Gr, R.

        Returns:
            np.ndarray: Array of shape (height//2, width//2, 4) containing the four Bayer planes
        """
        # Get the raw array dimensions
        height, width = self.raw_array.shape

        # Create output array for the four planes
        planes = np.zeros((height//2, width//2, 4), dtype=np.float32)

        array_bggr = self.convert_BGGR(self.raw_array)

        # Extract each plane, we can now assume BGGR order
        planes[..., 0] = array_bggr[0::2, 0::2]  # B
        planes[..., 1] = array_bggr[0::2, 1::2]  # Gb
        planes[..., 2] = array_bggr[1::2, 0::2]  # Gr
        planes[..., 3] = array_bggr[1::2, 1::2]  # R

        planes -= self.get_black_level()
        planes /= (self.get_white_level() - self.get_black_level())
        planes[..., 0] *= max(self.get_camera_white_balance()[2], 1)  # blue
        planes[..., 3] *= max(self.get_camera_white_balance()[0], 1)  # red
        #planes = planes.clip(0, 1)

        #ccm_bayer = self.get_bayer_ccm()
        #planes = planes @ np.transpose(ccm_bayer)

        #planes = planes.clip(0, 1)

        #gamma_lut, _ = self.get_gamma_luts()
        #planes = (planes * 65535).astype(np.uint16)
        #planes = gamma_lut[planes].astype(np.float32) / 65535
        #planes = np.sqrt(planes)

        return planes

    def fake_rgb(self) -> np.ndarray:
        """
        Generate a fake RGB image from the raw array.

        Returns:
            np.ndarray: Fake RGB image array
        """
        planes = self.get_bayer_planes()
        h, w = planes.shape[:2]
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[..., 0] = planes[..., 3]
        rgb[..., 1] = (planes[..., 1] + planes[..., 2]) / 2
        rgb[..., 2] = planes[..., 0]
        rgb = (rgb * 255).clip(0, 255).astype(np.uint8)

        return rgb

    def set_bayer_planes(self, planes: np.ndarray) -> None:
        """
        Copy the four Bayer planes back into the raw array.

        Args:
            planes (np.ndarray): Array of shape (height//2, width//2, 4) containing the four Bayer planes
                                in the order B, Gb, Gr, R
        """
        # Get the raw array dimensions
        height, width = self.raw_array.shape

        # Verify input shape
        if planes.shape != (height//2, width//2, 4):
            raise ValueError(f"Expected planes shape {(height//2, width//2, 4)}, got {planes.shape}")

        #planes = planes.clip(0, 1)
        #_, inv_gamma_lut = self.get_gamma_luts()
        #planes = (planes * 65535).astype(np.uint16)
        #planes = inv_gamma_lut[planes].astype(np.float32) / 65535
        #planes = planes * planes

        #ccm_bayer = self.get_bayer_ccm()
        #inv_ccm_bayer = np.linalg.inv(ccm_bayer)
        #planes = planes @ np.transpose(inv_ccm_bayer)
        #planes = planes.clip(0, 1)

        planes[..., 0] /= max(self.get_camera_white_balance()[2], 1)  # blue
        planes[..., 3] /= max(self.get_camera_white_balance()[0], 1)  # red
        planes *= (self.get_white_level() - self.get_black_level())
        planes += self.get_black_level() + 0.5
        planes = planes.clip(0, self.get_white_level())

        # Turn the planes into a single BGGR array.
        array_bggr = np.zeros((height, width), dtype=self.raw_array.dtype)
        array_bggr[0::2, 0::2] = planes[..., 0]  # B
        array_bggr[0::2, 1::2] = planes[..., 1]  # Gb
        array_bggr[1::2, 0::2] = planes[..., 2]  # Gr
        array_bggr[1::2, 1::2] = planes[..., 3]  # R

        # Convert the BGGR array back to native Bayer order before writing back to the raw array.
        self.raw_array[...] = self.convert_BGGR(array_bggr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process a DNG file and save as RGB image')
    parser.add_argument('-i', '--input', type=str, required=True, help='Input DNG file path')
    parser.add_argument('-o', '--output', type=str, required=True, help='Output RGB image file path')
    parser.add_argument('-d', '--dpc', action='store_true', help='Enable DPC (Defective Pixel Correction)')
    parser.add_argument('-t', '--tuning', type=str, help='Optional tuning file path')

    args = parser.parse_args()

    # Load tuning file if provided, otherwise let Dng class handle it
    tuning = Tuning(args.tuning) if args.tuning else None
    dng = Dng(args.input, tuning=tuning)

    #rgb = dng.process(dpc=args.dpc)
    rgb = dng.fake_rgb()
    if not args.output.endswith(".png"):
        rgb = (rgb >> 8).astype(np.uint8)
    Dng.save_rgb(args.output, rgb)