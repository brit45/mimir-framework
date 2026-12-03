#pragma once
#include <string_view>
namespace evolution {
inline constexpr std::string_view microscopyVertex=R"GLSL(
#version 120
uniform float seed;
uniform float cycle;
uniform float kind;
varying vec3 local;
varying vec3 normalEye;
varying vec3 eye;
void main() {
    vec3 p=gl_Vertex.xyz;
    if(kind<0.5) {
        float uneven=0.025*sin(p.x*4.0+seed)*sin(p.y*5.0+seed*0.7)+0.017*sin(p.z*6.0-seed);
        p*=1.0+uneven;
        float division=smoothstep(0.91,1.0,cycle);
        p.x*=1.0+0.35*division;
        p.yz*=1.0-0.42*division*exp(-p.x*p.x*7.0);
    }
    local=p;
    normalEye=normalize(gl_NormalMatrix*gl_Normal);
    eye=(gl_ModelViewMatrix*vec4(p,1.0)).xyz;
    gl_Position=gl_ProjectionMatrix*vec4(eye,1.0);
}
)GLSL";
inline constexpr std::string_view microscopyFragment=R"GLSL(
#version 120
uniform float seed;
uniform float cycle;
uniform float kind;
uniform float focusDepth;
uniform float selected;
varying vec3 local;
varying vec3 normalEye;
varying vec3 eye;
float noise(vec3 p) {
    vec3 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);
    float a=dot(i,vec3(127.1,311.7,74.7));
    float n000=fract(sin(a)*43758.5453),n100=fract(sin(a+127.1)*43758.5453);
    float n010=fract(sin(a+311.7)*43758.5453),n110=fract(sin(a+438.8)*43758.5453);
    float n001=fract(sin(a+74.7)*43758.5453),n101=fract(sin(a+201.8)*43758.5453);
    float n011=fract(sin(a+386.4)*43758.5453),n111=fract(sin(a+513.5)*43758.5453);
    return mix(mix(mix(n000,n100,f.x),mix(n010,n110,f.x),f.y),mix(mix(n001,n101,f.x),mix(n011,n111,f.x),f.y),f.z);
}
void main() {
    vec3 n=normalize(normalEye);
    float facing=abs(dot(n,normalize(-eye)));
    float rim=pow(1.0-facing,2.6);
    float focus=exp(-pow(((-eye.z)-focusDepth)/48.0,2.0));
    float broad=noise(local*7.0+seed);
    float fine=noise(local*29.0+seed*0.3);
    float speck=smoothstep(0.66,0.85,fine);
    vec3 color;
    float alpha;
    if(kind<0.5) {
        float granules=(0.09*(broad-0.5)+0.12*speck)*focus;
        color=vec3(0.73,0.77,0.70)-granules;
        color=mix(color,vec3(0.29,0.36,0.31),rim*(0.70+0.18*selected)*focus);
        // A thin pale halo next to the dark membrane evokes phase contrast.
        float halo=exp(-pow((facing-0.27)/0.11,2.0));
        color+=vec3(0.15)*halo*focus;
        alpha=(0.14+0.50*rim+0.10*speck)*(0.35+0.65*focus);
    } else if(kind<1.5) {
        float chromatin=0.13*broad+0.12*speck*focus;
        color=vec3(0.48,0.51,0.46)-chromatin;
        color+=0.10*facing;
        alpha=(0.44+0.12*rim)*(0.35+0.65*focus);
    } else {
        color=vec3(0.42,0.47,0.39)+0.12*broad;
        alpha=0.35*(0.3+0.7*focus);
    }
    gl_FragColor=vec4(clamp(color,0.0,1.0),alpha);
}
)GLSL";
} // namespace evolution
