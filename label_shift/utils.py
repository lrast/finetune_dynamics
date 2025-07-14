# utilities

def remove_gradients(model, keys):
    modules = dict(model.named_modules())

    for key in keys:
        for param in modules[key].parameters():
            param.requires_grad = False


def all_grad(x):
    return all(map(lambda y: y.requires_grad, x.parameters()))


def any_grad(x):
    return any(map(lambda y: y.requires_grad, x.parameters()))


def equal_params(x, y):
    return all(map(lambda pair: (pair[0] == pair[1]).all(), zip(x.parameters(), y.parameters())) )


def find_frozen(model):
    modules = dict(model.named_modules())

    return {key: all_grad(module) for key, module in modules.items()}
