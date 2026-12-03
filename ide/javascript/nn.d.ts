// JS composition API. Numerical execution and storage belong to native Mimir.
declare namespace Mimir.nn {
  type Input = number[] | Float32Array | Float64Array | Input[];
  interface BuildOptions {
    input_shape?: number[];
    name?: string;
    seed?: number;
    init?: string | false;
    allocate?: boolean;
    config?: Record<string, any>;
  }
  interface MPKOptions {
    compile?: boolean | string;
    name?: string;
    author?: string;
    description?: string;
  }
  interface Graph {
    name: string;
    config: Record<string, any>;
    input_shape: number[];
    outputs: string[];
    layers: {name: string; type: string; params: Record<string, any>; inputs: string[]; output: string}[];
  }
  interface Tensor {
    readonly shape: number[];
    add(other: Tensor): Tensor;
    mul(other: Tensor): Tensor;
    reshape(...shape: number[] | [number[]]): Tensor;
    view(...shape: number[] | [number[]]): Tensor;
  }
  interface Module {
    (input: Input, training?: boolean): number[];
    (...inputs: Tensor[]): Tensor;
  }
  class Module {
    training: boolean;
    forward(...inputs: any[]): any;
    build(options?: BuildOptions): this;
    allocate(options?: {init?: string | false; seed?: number}): this;
    toGraph(options?: BuildOptions): Graph;
    train(mode?: boolean): this;
    eval(): this;
    zeroGrad(): this;
    backward(gradient: Input): this;
    step(lr?: number, optimizer?: string): this;
    save(path: string, format?: SerializationFormat, options?: SaveOptions): any;
    exportMPK(path: string, options?: MPKOptions): any;
  }
  class Layer extends Module {
    constructor(type: string, params?: Record<string, any>, outputShape?: number[]);
  }
  class Sequential extends Module {
    constructor(...layers: Module[] | [Module[]] | [Record<string, Module>]);
  }
  class ModuleList extends Array<Module> {
    constructor(...layers: Module[] | [Module[]]);
    append(layer: Module): this;
  }
  class Linear extends Module {
    constructor(inFeatures: number, outFeatures: number, options?: boolean | {bias?: boolean});
  }
  class Conv2d extends Module {
    constructor(inChannels: number, outChannels: number, kernelSize: number | [number, number], options?: {
      bias?: boolean; stride?: number | [number, number]; padding?: number | [number, number];
      dilation?: number | [number, number]; groups?: 1;
    });
  }
  class Flatten extends Module { constructor(startDim?: number, endDim?: number); }
  class Reshape extends Module { constructor(shape: number[]); }
  class LayerNorm extends Module {
    constructor(shape: number | number[], options?: {eps?: number; bias?: boolean; affine?: boolean; elementwise_affine?: boolean});
  }
  class RMSNorm extends Module { constructor(size: number, options?: {eps?: number; affine?: boolean}); }
  class Identity extends Module {}
  class ReLU extends Module {}
  class Tanh extends Module {}
  class Sigmoid extends Module {}
  class SiLU extends Module {}
  class GELU extends Module { constructor(options?: 'tanh' | {approximate?: 'tanh'}); }
  class LeakyReLU extends Module { constructor(negativeSlope?: number); }
  class Dropout extends Module { constructor(p?: number); }
  class Softmax extends Module { constructor(axis?: number); }
  class LogSoftmax extends Module { constructor(axis?: number); }
  class Add extends Module { forward(a: Tensor, b: Tensor): Tensor; }
  class Multiply extends Add {}
  interface Concat { (...inputs: Tensor[] | [Tensor[]]): Tensor; }
  class Concat extends Module { constructor(axis?: number); forward(...inputs: Tensor[] | [Tensor[]]): Tensor; }
  function add(a: Tensor, b: Tensor): Tensor;
  function mul(a: Tensor, b: Tensor): Tensor;
  function cat(inputs: Tensor[], axis?: number): Tensor;
}
declare const nn: typeof Mimir.nn;
