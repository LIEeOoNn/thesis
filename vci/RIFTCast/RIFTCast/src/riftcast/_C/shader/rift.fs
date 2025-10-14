#version 330 core

#include "num_cameras.glsl"

layout (location = 0) out vec4 fragColor;
layout (location = 1) out int outEntityID;
layout (location = 2) out int visibility;
layout (location = 3) out vec4 out_depth;
layout (location = 4) out vec4 fragNormal;

in VS_OUT
{
    vec3 frag_pos;
    vec3 frag_projected[NUM_CAMERAS];
    vec3 frag_normal;
    vec3 frag_projected_mapping;
} fs_in;

uniform sampler3D texture_tensor;
uniform vec3 cam_position_mapping;
uniform int entityID;
uniform sampler2D depth_maps[NUM_CAMERAS];
uniform sampler2D normal_maps[NUM_CAMERAS];
uniform vec3 cam_positions[NUM_CAMERAS];
uniform mat4 cam_view_projections[NUM_CAMERAS];
uniform mat4 cam_views[NUM_CAMERAS]; // inverse views
uniform mat4 V;

uniform vec3 light_pos;

// this was the matrix that converted normals from
// camera space into OpenGL convention
// mat3 normal_mapping  = mat3(-1,0,0, 0,1,0, 0,0,1);

vec3 read_interpolated(vec3 uv)
{
    
    vec2 texSize = textureSize(texture_tensor, 0).rg;
    vec2 invTexSize = 1.0 / texSize * 0.5;

    vec4 c00 = texture(texture_tensor, vec3(uv.xy + invTexSize * vec2(-1,-1), uv.z));
    vec4 c10 = texture(texture_tensor, vec3(uv.xy + invTexSize * vec2(1,-1), uv.z));
    vec4 c01 = texture(texture_tensor, vec3(uv.xy + invTexSize * vec2(-1,1), uv.z));
    vec4 c11 = texture(texture_tensor, vec3(uv.xy + invTexSize * vec2(1,1), uv.z));

    vec2 fxy = fract(uv.xy * texSize - 0.5);

    vec4 c0 = mix(c00, c10, fxy.x);
    vec4 c1 = mix(c01, c11, fxy.x);

    return mix(c0, c1, fxy.y).rgb;
}

vec3 read_color(vec3 frag_uv)
{
    vec3 uv = frag_uv.xyz;
    uv.z += 0.001;
    return read_interpolated(uv);
}

// image space into ndc 
vec3 project_point(mat4 VP, vec3 point)
{
    vec4 image_space = VP * vec4(point, 1.0);
    vec3 projected = (image_space.xyz / image_space.w + 1.0) * 0.5;
    return projected;
}

// turbo colormap by Google
vec3 heatmap(float x) {
    const vec4 kRedVec4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kGreenVec4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const vec4 kBlueVec4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kRedVec2 = vec2(-152.94239396, 59.28637943);
    const vec2 kGreenVec2 = vec2(4.27729857, 2.82956604);
    const vec2 kBlueVec2 = vec2(-89.90310912, 27.34824973);

    x = clamp(x, 0.0, 1.0);
    vec4 v4 = vec4(1.0, x, x * x, x * x * x);
    vec2 v2 = v4.zw * v4.z;

    return vec3(
        dot(v4, kRedVec4)   + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4)  + dot(v2, kBlueVec2)
    );
}


void main()
{   
    vec3 frag_normal = normalize(fs_in.frag_normal);

    vec3 pixel_color = vec3(0);
    float pixel_weight = 0;
    vec3 pred_normal = vec3(0);

    vec3 view_dir_main = normalize(fs_in.frag_pos - cam_position_mapping);
    vec3 world_vertex = fs_in.frag_pos;

    vec3 colors[NUM_CAMERAS];
    float weights[NUM_CAMERAS];
    vec3 normals[NUM_CAMERAS];
    vec3 geo_normals[NUM_CAMERAS];
    
    int num_visible = 0;

    for(int i = 0; i < NUM_CAMERAS; ++i)
    {
        weights[i] = 0;
        colors[i] = vec3(0);
        vec3 projected = project_point(cam_view_projections[i], world_vertex);
        vec3 view_dir =  normalize(cam_positions[i] - world_vertex);

        if(projected.x < 0. || projected.x > 1. || projected.y < 0. || projected.y > 1.) continue;

        float current_depth = projected.z;
        float closest_depth = texture(depth_maps[i], projected.xy).r;

        if(current_depth - 6e-5 <= closest_depth && dot(frag_normal, view_dir) > -1)
        {
            ++num_visible;
            // normal from normal map
            vec3 closest_normal = texture(normal_maps[i], projected.xy).rgb; // [0,1]
            closest_normal = closest_normal * 2.0 - 1.0; // [-1,1]
            closest_normal.x = -closest_normal.x;
            closest_normal = normalize(closest_normal);

            vec3 cam_normal = closest_normal;
            
            float weight = pow(max(0., dot(frag_normal, view_dir)),2.0) * 
                           pow(max(0.0, -dot(view_dir, view_dir_main)),16.0);
            colors[i] = read_color(vec3(projected.xy, float(i)/float(NUM_CAMERAS)));
            weights[i] = weight;
            normals[i] = cam_normal;    
            geo_normals[i] = frag_normal;
        }
    }

    for(int i = 0; i < NUM_CAMERAS; ++i)
    {
        pixel_weight += weights[i];
        pixel_color += weights[i] * colors[i];
        pred_normal += weights[i] * normals[i];
    }
    pixel_color = pixel_color / pixel_weight;
    pred_normal = normalize(pred_normal / pixel_weight);
    // convert predicted normal to world space where its a weighted normal 
    vec3 world_normal = inverse(mat3(V))* pred_normal;

    if(pixel_weight < 1e-5)
    {
        num_visible = 0;
        pixel_color = vec3(0);
        pred_normal = frag_normal;
    }

    fragColor = vec4(pixel_color, 1.0);

    // angular error 
    float cosTheta = clamp(dot(normalize(frag_normal), normalize(world_normal)), -1.0, 1.0);
    float angle = degrees(acos(cosTheta));
    float normErr = clamp(angle / 90.0, 0.0, 1.0);
    // heatmap
    //fragColor = vec4(heatmap(normErr), 1.0);
    // gray scale
    //fragColor = vec4(vec3(normErr), 1.0);

    // for rotating light 
    //vec3 light_dir = normalize(light_pos - world_vertex);
    vec3 light_dir = vec3(0.0,1.0,0.0);
    // here we can switch between using the predicted normal or the geometric normal
    float lambert = max(0.0, dot(world_normal, light_dir));
    fragColor *= vec4(lambert, lambert, lambert, 1.0);

    // false color viz of normals
    // fragColor     = vec4(pred_normal * 0.5 + 0.5, 1.0);                  // camera space normal 
    // fragColor     = vec4(mat3(V)*fs_in.frag_normal * 0.5 + 0.5, 1.0);    // camera space normal
    // fragColor     = vec4(fs_in.frag_normal * 0.5 + 0.5, 1.0);             // world space normal
    // fragColor     = vec4(inverse(mat3(V))*pred_normal * 0.5 + 0.5, 1.0); // world space normal

    outEntityID = entityID;
    visibility = num_visible;
    out_depth = vec4(vec3(gl_FragCoord.z), 1);

    fragNormal = vec4(frag_normal, 1);
}