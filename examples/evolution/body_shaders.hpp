#pragma once
namespace evolution {
// Analytic material approximation, not a calibrated skin or subsurface transport model.
inline constexpr const char* bodyVertex=R"GLSL(
#version 120
varying vec3 eyePosition;
varying vec3 eyeNormal;
varying vec3 materialPosition;
varying vec4 albedo;
void main(){
    vec4 p=gl_ModelViewMatrix*gl_Vertex;
    gl_ClipVertex=p;
    eyePosition=p.xyz;eyeNormal=normalize(gl_NormalMatrix*gl_Normal);
    materialPosition=gl_Vertex.xyz;albedo=gl_Color;gl_Position=gl_ProjectionMatrix*p;
}
)GLSL";
inline constexpr const char* bodyFragment=R"GLSL(
#version 120
varying vec3 eyePosition;
varying vec3 eyeNormal;
varying vec3 materialPosition;
varying vec4 albedo;
uniform float roughness;
uniform float tissueWarmth;
uniform vec3 fibreAxis;
uniform float fibreStrength;
uniform float hydration;
uniform float vitality;
float grain(vec3 p){return sin(p.x+sin(p.y*1.71))*sin(p.y+sin(p.z*1.37))*sin(p.z+sin(p.x*.83));}
const float PI=3.14159265;
vec3 illuminate(vec3 N,vec3 V,vec3 L,vec3 light,vec3 base){
    vec3 H=normalize(V+L);
    float nl=max(dot(N,L),0.0),nv=max(dot(N,V),0.001),nh=max(dot(N,H),0.0),vh=max(dot(V,H),0.0);
    float a=roughness*roughness,a2=a*a;
    float denom=nh*nh*(a2-1.0)+1.0;
    float D=a2/max(PI*denom*denom,0.0001);
    float k=(roughness+1.0)*(roughness+1.0)/8.0;
    float G=(nl/(nl*(1.0-k)+k))*(nv/(nv*(1.0-k)+k));
    vec3 F=vec3(0.028)+vec3(0.972)*pow(1.0-vh,5.0);
    vec3 specular=D*G*F/max(4.0*nl*nv,0.001);
    vec3 diffuse=(vec3(1.0)-F)*base/PI;
    // A modest warm wrap is only a visual approximation of soft tissue scattering.
    float wrap=max((dot(N,L)+0.35)/1.35,0.0)-nl;
    return (diffuse*nl+specular*nl+base*vec3(0.65,0.25,0.12)*max(wrap,0.0)*tissueWarmth)*light;
}
void main(){
    vec3 N=normalize(eyeNormal),V=normalize(-eyePosition);
    if(!gl_FrontFacing)N=-N;
    vec3 axis=normalize(fibreAxis);
    vec3 across=cross(axis,vec3(0.0,0.0,1.0));
    if(length(across)<0.01)across=cross(axis,vec3(0.0,1.0,0.0));
    across=normalize(across);
    float longitudinal=dot(materialPosition,axis),transverse=dot(materialPosition,across);
    float fibre=sin(transverse*2.8+0.65*sin(longitudinal*.19)+grain(materialPosition*.13));
    float pores=grain(materialPosition*1.9),veining=grain(materialPosition*.08);
    // Irregular bundles, fine pores and a moist dielectric surface; no texture seams.
    N=normalize(N+0.035*fibreStrength*fibre*normalize(gl_NormalMatrix*across));
    vec3 pigment=mix(vec3(.58,.48,.42),albedo.rgb,.7+.3*vitality);
    vec3 base=pow(max(pigment*(1.0+.065*fibreStrength*fibre+.018*pores+.045*veining),vec3(0.0)),vec3(2.2));
    base*=.94+.06*hydration;
    vec3 L=normalize(gl_LightSource[0].position.xyz-eyePosition);
    vec3 fill=normalize(gl_LightSource[1].position.xyz-eyePosition);
    vec3 radiance=base*0.24;
    radiance+=illuminate(N,V,L,vec3(2.7,2.45,2.2),base);
    radiance+=illuminate(N,V,fill,vec3(0.65,0.82,1.05),base);
    vec3 mapped=radiance/(vec3(1.0)+radiance);
    gl_FragColor=vec4(pow(mapped,vec3(1.0/2.2)),albedo.a);
}
)GLSL";
}
