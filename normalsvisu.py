import moderngl
import numpy as np
from PIL import Image
import moderngl_window as mglw


class NormalMapViewer(mglw.WindowConfig):
    window_size = (800, 600)
    resource_dir = '.'
    title = "Normal Map Viewer"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        # Load shader
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                in vec2 in_pos;
                in vec2 in_uv;
                out vec2 v_uv;
                void main() {
                    v_uv = in_uv;
                    gl_Position = vec4(in_pos, 0.0, 1.0);
                }
            """,
            fragment_shader="""
                #version 330
                in vec2 v_uv;
                out vec4 f_color;
                uniform sampler2D normal_map;
                uniform vec3 light_dir;

                void main() {
                    vec3 normal = texture(normal_map, v_uv).rgb;
                    normal = normalize(normal * 2.0 - 1.0);
                    float intensity = max(dot(normal, normalize(light_dir)), 0.0);
                    f_color = vec4(vec3(intensity), 1.0);
                }
            """
        )

        # Fullscreen quad with UVs
        vertices = np.array([
            # x, y,   u, v
            -1, -1,   0, 0,
             1, -1,   1, 0,
            -1,  1,   0, 1,
             1,  1,   1, 1,
        ], dtype='f4')

        self.vbo = self.ctx.buffer(vertices.tobytes())
        self.vao = self.ctx.vertex_array(
            self.prog,
            [
                (self.vbo, '2f 2f', 'in_pos', 'in_uv')
            ]
        )

        # Load normal map texture
        img = Image.open("normal_map.png").convert("RGB").transpose(Image.FLIP_TOP_BOTTOM)
        self.texture = self.ctx.texture(img.size, 3, img.tobytes())
        self.texture.use(location=0)
        self.prog['normal_map'].value = 0

        self.angle = 0.0

    def render(self, time: float, frame_time: float):
        self.ctx.clear(0.1, 0.1, 0.1)
        self.angle += 0.01

        light_dir = np.array([
            np.sin(self.angle),
            0.0,
            np.cos(self.angle)
        ], dtype='f4')
        self.prog['light_dir'].value = tuple(light_dir)

        self.vao.render(moderngl.TRIANGLE_STRIP)


if __name__ == '__main__':
    mglw.run_window_config(NormalMapViewer)
