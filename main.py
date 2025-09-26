import os
import cv2
import numpy as np
from scipy.fftpack import dct, idct
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# === JPEG quantization table (luminance Q=50) ===
Q50 = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99]
])

# ===== DCT / IDCT cho block 8x8 =====
def dct2(block):
    return dct(dct(block.T, norm="ortho").T, norm="ortho")

def idct2(block):
    return idct(idct(block.T, norm="ortho").T, norm="ortho")

# ===== Giấu tin (mô phỏng DCT-domain trên ảnh đã giải nén) =====
# Nhúng 1 bit/khối ở hệ số AC (4,3). Thêm header 32-bit độ dài (byte).
def text_to_bits(s: str) -> str:
    return "".join(f"{ord(c):08b}" for c in s)

def int32_to_bits(n: int) -> str:
    return format(n, '032b')

def bits_to_text(bits: str) -> str:
    return "".join(chr(int(bits[i:i+8], 2)) for i in range(0, len(bits), 8))

def bits32_to_int(bits32: str) -> int:
    val = 0
    for b in bits32:
        val = (val << 1) | int(b)
    return val

def hide_message(img_bgr: np.ndarray, message: str, ac_pos=(4, 3)) -> np.ndarray:
    if not message:
        raise ValueError("Thông điệp rỗng.")

    # --- BGR -> YCrCb ---
    ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y, Cb, Cr = cv2.split(ycbcr)

    h, w = Y.shape
    Y = Y - 128.0  # shift

    # Bitstream: [32 bit length][payload]
    payload = text_to_bits(message)
    header = int32_to_bits(len(message))
    bits = header + payload
    need_bits = len(bits)

    # Sức chứa: số khối 8x8 (1 bit/khối)
    capacity = (h // 8) * (w // 8)
    if need_bits > capacity:
        raise ValueError(f"Thông điệp quá dài. Cần {need_bits} bit, chứa tối đa {capacity} bit.")

    outY = np.zeros_like(Y)
    bi = 0
    r, c = ac_pos

    # Duyệt khối 8x8, nhúng LSB của hệ số (4,3)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            blk = Y[y:y+8, x:x+8]
            if blk.shape != (8, 8):
                outY[y:y+8, x:x+8] = blk  # lẻ, bỏ qua
                continue

            d = dct2(blk)
            q = np.round(d / Q50)

            if bi < need_bits:
                b = int(bits[bi])
                coef = int(q[r, c])
                # đồng bộ LSB theo b với thay đổi tối thiểu
                if (coef & 1) != b:
                    coef = coef + 1 if coef >= 0 else coef - 1
                q[r, c] = coef
                bi += 1

            d = q * Q50
            outY[y:y+8, x:x+8] = idct2(d)

     # Clip + merge lại
    outY = np.clip(outY + 128.0, 0, 255)
    stego = cv2.merge([outY, Cb, Cr]).astype(np.uint8)
    
    # YCrCb -> BGR
    stego_bgr = cv2.cvtColor(stego, cv2.COLOR_YCrCb2BGR)
    return stego_bgr

def extract_message(img_bgr: np.ndarray, ac_pos=(4, 3)) -> str:
    # --- BGR -> YCrCb ---
    ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y, Cb, Cr = cv2.split(ycbcr)

    h, w = Y.shape
    Y = Y - 128.0
    r, c = ac_pos

    bits = []

    # Lấy đủ 32 bit đầu
    bi = 0
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            blk = Y[y:y+8, x:x+8]
            if blk.shape != (8, 8):
                continue

            d = dct2(blk)
            q = np.round(d / Q50)
            coef = int(q[r, c])
            bits.append(str(coef & 1))
            bi += 1

            if bi >= 32:
                break
        if bi >= 32:
            break
        
    if len(bits) < 32:
        return ""

    msg_len = bits32_to_int("".join(bits))
    if msg_len <= 0:
        return ""

    # Cần thêm msg_len*8 bit
    need_more = msg_len * 8
    bits_payload = []
    read = 0
    block_idx = 0

    for y in range(0, h, 8):
        for x in range(0, w, 8):
            blk = Y[y:y+8, x:x+8]
            if blk.shape != (8, 8):
                continue

            d = dct2(blk)
            q = np.round(d / Q50)

            if block_idx >= 32:  # bỏ qua 32 khối đầu (header)
                coef = int(q[r, c])
                bits_payload.append(str(coef & 1))
                read += 1
                if read >= need_more:
                    break

            block_idx += 1
        if read >= need_more:
            break

    if len(bits_payload) < need_more:
        return ""

    return bits_to_text("".join(bits_payload))

def psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    PIX = 255.0
    return 20 * np.log10(PIX / np.sqrt(mse))

# ===== GUI =====
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("DCT Steganography (OpenCV + SciPy)")
        self.root.geometry("980x640")

        self.cover_color = None
        self.stego_color = None
        self.cover_path = None

        # Top controls
        top = tk.Frame(root)
        top.pack(fill=tk.X, padx=10, pady=10)

        tk.Button(top, text="Chọn ảnh JPEG/PNG", command=self.choose_image).pack(side=tk.LEFT, padx=5)

        tk.Label(top, text="Thông điệp:").pack(side=tk.LEFT, padx=(15,5))
        self.msg_var = tk.StringVar(value="HELLO DCT")
        tk.Entry(top, textvariable=self.msg_var, width=40).pack(side=tk.LEFT, padx=5)

        tk.Label(top, text="AC dòng:").pack(side=tk.LEFT, padx=(5,2))
        self.ac_row = tk.IntVar(value=4)
        tk.Entry(top, textvariable=self.ac_row, width=3).pack(side=tk.LEFT, padx=2)

        tk.Label(top, text="AC cột:").pack(side=tk.LEFT, padx=(5,2))
        self.ac_col = tk.IntVar(value=3)
        tk.Entry(top, textvariable=self.ac_col, width=3).pack(side=tk.LEFT, padx=2)

        tk.Button(top, text="Giấu tin", command=self.do_embed).pack(side=tk.LEFT, padx=10)
        tk.Button(top, text="Giải tin", command=self.do_extract).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="Lưu ảnh stego", command=self.save_stego).pack(side=tk.LEFT, padx=10)

        # Status line
        self.status = tk.StringVar(value="Sẵn sàng.")
        tk.Label(root, textvariable=self.status, anchor="w").pack(fill=tk.X, padx=10)

        # Image panels
        mid = tk.Frame(root)
        mid.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.lbl_cover = tk.Label(mid, text="Ảnh gốc", bd=1, relief="sunken")
        self.lbl_cover.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=5, pady=5)

        self.lbl_stego = tk.Label(mid, text="Ảnh sau khi giấu", bd=1, relief="sunken")
        self.lbl_stego.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=5, pady=5)

        # Bottom info
        bot = tk.Frame(root)
        bot.pack(fill=tk.X, padx=10, pady=(0,10))
        self.info_var = tk.StringVar(value="")
        tk.Label(bot, textvariable=self.info_var, anchor="w").pack(fill=tk.X)

    def capacity_info(self, img):
        """Trả về thông tin dung lượng giấu được trong ảnh"""
        if len(img.shape) == 2:
            h, w = img.shape
            channels = 1
        else:
            h, w, channels = img.shape
        capacity_bits = (h // 8) * (w // 8)  # vì giấu 1 bit/khối 8x8
        return f"Sức chứa tối đa: {capacity_bits} bit (~{capacity_bits//8} bytes)"

    def choose_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff")]
        )
        if not path:
            return

        self.cover_path = path
        try:
            from PIL import Image
            import numpy as np
            import cv2

            # Đọc ảnh bằng Pillow để chắc chắn không lỗi
            pil = Image.open(path).convert("RGB")
            img = np.array(pil)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # đưa về BGR như OpenCV
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không mở được ảnh.\n{e}")
            return

        self.cover_color = img

        self.show_image(self.lbl_cover, self.cover_color)
        self.lbl_stego.config(image="", text="Ảnh sau khi giấu")
        self.status.set(
            f"Đã mở: {os.path.basename(path)} (size: {img.shape[1]}×{img.shape[0]})"
        )
        self.info_var.set(self.capacity_info(img))


    def show_image(self, label: tk.Label, img: np.ndarray):
        if img is None:
            return

        if len(img.shape) == 3:  # ảnh màu
            h, w, _ = img.shape
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # fix màu
            pil = Image.fromarray(img_rgb)
        else:  # ảnh xám
            h, w = img.shape
            pil = Image.fromarray(img)

        longest = max(h, w)
        scale = 440 / float(longest) if longest > 440 else 1.0
        pil = pil.resize((int(w * scale), int(h * scale)))

        tkimg = ImageTk.PhotoImage(pil)
        label.config(image=tkimg, text="")
        label.image = tkimg  # giữ ref


    def do_embed(self):
        if self.cover_color is None:
            messagebox.showerror("Lỗi", "Chưa chọn ảnh.")
            return

        msg = self.msg_var.get()
        try:
            # Giấu tin trực tiếp trên ảnh màu BGR
            self.stego_color = hide_message(self.cover_color, msg, ac_pos=(self.ac_row.get(), self.ac_col.get()))

            # Hiển thị ảnh màu sau khi giấu
            self.show_image(self.lbl_stego, self.stego_color)

            self.status.set("Đã giấu tin.")
            p = psnr(self.cover_color, self.stego_color)
            self.info_var.set(self.capacity_info(self.cover_color) + f"  |  PSNR: {p:.2f} dB")
        except Exception as e:
            messagebox.showerror("Lỗi giấu tin", str(e))

    def do_extract(self):
        if self.cover_color is None:
            messagebox.showerror("Lỗi", "Chưa chọn ảnh.")
            return

        try:
            msg = extract_message(self.cover_color, ac_pos=(self.ac_row.get(), self.ac_col.get()))
            if msg:
                messagebox.showinfo("Thông điệp", msg)
                self.status.set(f"Đã giải tin ({len(msg)} ký tự).")
            else:
                messagebox.showwarning("Kết quả", "Không tìm thấy thông điệp hợp lệ.")
        except Exception as e:
            messagebox.showerror("Lỗi giải tin", str(e))

    def save_stego(self):
        if not hasattr(self, "stego_color") or self.stego_color is None:
            messagebox.showerror("Lỗi", "Chưa có ảnh stego để lưu.")
            return

        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[
                ("JPEG", "*.jpg;*.jpeg"),
                ("PNG", "*.png"),
                ("BMP", "*.bmp")
            ]
        )
        if not path:
            return

        try:
            img = self.stego_color
            # ép về uint8 và 3 kênh BGR
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            if len(img.shape) == 2:  # grayscale thì convert sang BGR
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

            ok = cv2.imwrite(path, img)
            if ok:
                self.status.set(f"Đã lưu: {os.path.basename(path)}")
            else:
                messagebox.showerror("Lỗi", "Lưu ảnh thất bại (imwrite trả về False).")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lưu ảnh thất bại: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
