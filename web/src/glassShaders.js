import { ShaderChunk } from "three";

// r160's bicubic sampler queries lod + 1 even at the final mip (zero-sized
// textureSize). Clamp both levels and use the actual ceil level's texel size.
// A single NaN in refraction can spread through the bloom chain.
export function guardTransmissionMips(shader) {
  const chunk = ShaderChunk.transmission_pars_fragment
    .replace(
      "vec2 fLodSize = vec2( textureSize( sampler, int( lod ) ) );",
      `float maxLod = floor( log2( max( transmissionSamplerSize.x, transmissionSamplerSize.y ) ) );
      lod = clamp( lod, 0.0, maxLod );
      vec2 fLodSize = vec2( textureSize( sampler, int( floor( lod ) ) ) );`,
    )
    .replace(
      "vec2 cLodSize = vec2( textureSize( sampler, int( lod + 1.0 ) ) );",
      "vec2 cLodSize = vec2( textureSize( sampler, int( ceil( lod ) ) ) );",
    );
  shader.fragmentShader = shader.fragmentShader.replace(
    "#include <transmission_pars_fragment>",
    chunk,
  );
}

// pow is undefined for negative bases, including tiny floating-point overshoot
// of a normalized dot product. This also protects the sculpture's 2.6 exponent.
export const glassFacing =
  "max(0.0, 1.0 - clamp(abs(dot(normal, normalize(vViewPosition))), 0.0, 1.0))";
