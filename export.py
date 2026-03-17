from dlnne import Builder, Parser
import typer

def main(
    onnx: str = typer.Option(..., help="Path to the ONNX model file"),
    save_engine: str = typer.Option(..., help="Path to save the serialized engine file"),
    inputs: list[str] = typer.Option([], help="Input name and shape in the format name:dim1,dim2,..."),
    outputs: list[str] = typer.Option([], help="Output names"),
    max_batch_size: int = typer.Option(1, help="Maximum batch size for the engine"),
):
    builder = Builder()
    builder.config.max_batch_size = max_batch_size
    network = builder.create_network()
    parser = Parser()
    for input_str in inputs:
        name, shape_str = input_str.split(":")
        shape = tuple(map(int, shape_str.split(",")))
        assert parser.register_input(name, shape), f"Failed to register input {name} with shape {shape}"
    for output_name in outputs:
        assert parser.register_output(output_name), f"Failed to register output {output_name}"
    assert parser.parse(onnx, network), f"Failed to parse ONNX model {onnx}"
    engine = builder.build_engine(network)

    with open(save_engine, "wb") as f:
        f.write(engine.serialize())
    print(f"Engine saved to {save_engine}.")

if __name__ == "__main__":
    typer.run(main)
