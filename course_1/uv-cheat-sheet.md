# uv 虚拟环境与国内镜像速查表

## 1. 创建虚拟环境

在 WSL 的 Bash 中运行。

```bash
cd ~/laobing_LLM/course_1
uv venv
source .venv/bin/activate
python --version
```

需要指定版本时，把 `uv venv` 换成 `uv venv --python 3.12`。想直接使用 WSL 已安装的 Python，可以用 `uv venv --python /usr/bin/python3`。PyPI 镜像只负责 Python 包，uv 自动下载 Python 解释器时使用另一套下载源。

## 2. 安装依赖

```bash
# 仅为这条命令使用清华镜像
uv pip install requests --default-index https://pypi.tuna.tsinghua.edu.cn/simple

# 当前 Bash 会话中的 uv 命令都使用清华镜像
export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
```

| 要做什么                                          | 命令                                   |
| ------------------------------------------------- | -------------------------------------- |
| 安装单个包                                        | `uv pip install requests`            |
| 已有 `requirements.txt`，安装其中的依赖         | `uv pip install -r requirements.txt` |
| 已有由 uv 管理的 `pyproject.toml`，同步项目依赖 | `uv sync`                            |
| 把新依赖写入 uv 项目的 `pyproject.toml`         | `uv add requests`                    |
| 查看当前环境安装了哪些包                          | `uv pip list`                        |
| 退出已激活的虚拟环境                              | `deactivate`                         |

`uv sync` 会按需创建 `.venv`，切换镜像后也可能更新 `uv.lock` 里的下载地址。运行 Course 1 Notebook 时，可以在编辑器里选 `.venv/bin/python` 作为内核。

## 3. 镜像地址

| 镜像        | PyPI 索引                                    |
| ----------- | -------------------------------------------- |
| 清华 TUNA   | `https://pypi.tuna.tsinghua.edu.cn/simple` |
| 中科大 USTC | `https://mirrors.ustc.edu.cn/pypi/simple`  |
| 阿里云      | `https://mirrors.aliyun.com/pypi/simple/`  |

## 4. 设为 WSL 用户的默认镜像

在 `~/.config/uv/uv.toml` 中加入下面这段。如果文件已有默认索引，修改原来的条目。

```toml
[[index]]
url = "https://pypi.tuna.tsinghua.edu.cn/simple"
default = true
```

[uv 虚拟环境](https://docs.astral.sh/uv/pip/environments/) · [uv 镜像配置](https://docs.astral.sh/uv/configuration/indexes/) · [清华镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/) · [中科大镜像](https://mirrors.ustc.edu.cn/help/pypi.html) · [阿里云镜像](https://developer.aliyun.com/mirror/pypi)
