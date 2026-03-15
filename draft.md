# Control Bit 功能复现计划
# 来源: modern-gpu-simulator-micro-2025 (MICRO 2025 论文)
# 目标: 在全新的 Accel-Sim 代码库中复现

> 本文档提供逐步指令，指导在原版 Accel-Sim 中复现 **control bit** 调度功能。
> 涵盖：背景理论、数据结构、trace 格式、模拟器修改、配置参数、测试验证。

---

## 目录

1. [背景：什么是 Control Bits](#1-背景)
2. [架构总览：新旧对比](#2-架构总览)
3. [阶段一：Trace 层 — 采集与解析 Control Bits](#3-阶段一)
4. [阶段二：数据结构层 — 存储 Control Bits](#4-阶段二)
5. [阶段三：依赖状态 — Warp 级别的 Barrier/Stall 状态机](#5-阶段三)
6. [阶段四：调度器集成 — 消费 Control Bits](#6-阶段四)
7. [阶段五：配置参数与模式切换](#7-阶段五)
8. [阶段六：测试与验证](#8-阶段六)
9. [附录：Stall Counter 衰减数学](#9-附录)

---

## 1. 背景

### 1.1 什么是 Control Bits

NVIDIA SASS 指令（SM70+ / Volta 及以后架构）宽度为 128 位（16 字节）。
第二个 64 位字的高位部分编码了 **17 bit 的调度控制信息**，GPU 硬件 warp 调度器
在分派指令时读取这些 bit：

```
64 位字布局（encoded_instruction[1]，128 位指令的后半部分）：
+----------------------------------------------------------------+
| 63                         ...                         41 | 40:0 |
+----------------------------------------------------------------+
|             Control Bits（17 bits）                        | ... |
+----------------------------------------------------------------+

右移 41 位后（CCPos_arch_7x_8x = 41），提取出的 17 bit 值布局：

+--------+--------+--------+-------+----------+
| 16:11  | 10:8   |  7:5   |   4   |   3:0    |
+--------+--------+--------+-------+----------+
| wait   | read   | write  | yield | stall    |
| barrier| barrier| barrier| (取反)| count    |
| mask   | ID     | ID     |       | (0-15)   |
| 6 bits | 3 bits | 3 bits | 1 bit | 4 bits   |
+--------+--------+--------+-------+----------+
总计: 6 + 3 + 3 + 1 + 4 = 17 bits
```

### 1.2 各字段含义

| 字段 | 位域 | 取值范围 | 含义 |
|------|------|----------|------|
| `stall_count` | [3:0] | 0-15 | 发射此指令后，warp 的 stall 计数器设为该值。warp 无法发射下一条指令，直到计数器通过右移衰减到 0。 |
| `yield` | [4] | 0/1 | **编码中取反**：bit=0 表示 yield=true。yield 为 true 时，warp 主动让出调度权。存储为 `m_yield = 2`（一个 2 bit 计数器，2 个周期衰减到 0）。 |
| `write_barrier_id` | [7:5] | 0-6（7=无） | 若不为 7，此指令 **设置**（递增）指定的写屏障。当指令结果写回完成时，该屏障 **释放**（递减）。 |
| `read_barrier_id` | [10:8] | 0-6（7=无） | 若不为 7，此指令 **设置**（递增）指定的读屏障。当指令的源操作数从寄存器文件读取完成时，该屏障 **释放**（递减）。 |
| `wait_barrier_mask` | [16:11] | 6-bit 掩码 | 位掩码，指示此指令发射前必须等待哪些屏障（0-5）。若 bit `i` 置位，则屏障 `i` 的计数器必须 <= 0 才能发射。 |

### 1.3 为什么这对精度很重要

**Accel-Sim 基线** 使用运行时寄存器级���分板（Scoreboard）检测依赖：
- 平均绝对百分比误差（APE）: ~40%
- 不准确，因为模拟器在猜依赖时序

**使用 trace 中的 control bits** — 使用编译器的精确调度决策：
- 平均 APE: ~4%
- 精度提升 10 倍，因为它重放了真实 GPU 使用的完全相同的调度

---

## 2. 架构总览

### 2.1 Accel-Sim 基线调度（你现有的）

```
                    Scoreboard 依赖检测
                    （寄存器级追踪）
                            |
  +--------+  +--------+   v    +--------+  +---------+
  | 取指   |->| 译码   |->[ Scoreboard ]->| 发射   |->| 执行    |
  | Fetch  |  | Decode |   检查 RAW/WAW   | Issue  |  | Execute |
  +--------+  +--------+                  +--------+  +---------+
                            |
                            v
                     有冲突则阻塞
```

原版 Accel-Sim 中的关键文件：
- `shader.h` / `shader.cc`: `scheduler_unit::cycle()`, `shader_core_ctx::issue_warp()`
- `scoreboard.h` / `scoreboard.cc`: `Scoreboard::checkCollision()`, `reserveRegisters()`, `releaseRegisters()`

### 2.2 Control-Bit 调度（你将要添加的）

```
               Control-Bit 依赖检测
               （来自 trace，非推断）
                        |
  +--------+  +--------+  +----------+  +--------+  +---------+
  | 取指   |->| 译码   |->| Control  |->| 发射   |->| 执行    |
  | Fetch  |  | Decode |  |  Stage   |  | Issue  |  | Execute |
  +--------+  +--------+  | (屏障    |  +--------+  +---------+
                           |  注册)   |      |
                           +----------+      v
                                         检查：
                                         1. stall_counter == 0?
                                         2. yield 已就绪?
                                         3. wait_barriers 全就绪?
```

### 2.3 模式切换逻辑

系统同时支持两种模式，由 3 个条件控制：

```cpp
bool use_traditional_scoreboarding =
    !kernel_info->is_captured_from_binary ||   // kernel 不是来自真实 GPU trace
    config->is_remodeling_scoreboarding_enabled || // 强制使用 scoreboard 模式
    !config->is_trace_mode;                    // 不在 trace 驱动模式下

if (use_traditional_scoreboarding) {
    // 旧路径: Scoreboard RAW + WAW + WAR 检查
} else {
    // 新路径: Control bit stall/yield/barrier 检查
}
```

这意味着你可以同时运行两种模式并对比结果。

---

## 3. 阶段一：Trace 层 — 采集与解析 Control Bits

### 3.1 总览

Control bits 存在于编译好的 GPU 二进制（cubin）中��Tracer 必须：
1. 通过 `cuobjdump` 从可执行文件中提取 cubin
2. 反汇编获��带有十六进制编码指令字节的 SASS
3. 解析十六进制字节，提取 control bit 各字段
4. 存入 JSON 元数据文件（`enhanced_execution_info.json`）

### 3.2 Tracer 如何提取指令字节

NVBit tracer（在 `util/tracer_nvbit/tracer_tool/tracer_tool.cu` 中）执行：

```bash
# 步骤 1: 从可执行文件提取 cubin
cuobjdump <program_path> -xelf all -arch=sm_XX

# 步骤 2: 获取 SASS 反汇编
cuobjdump -sass ../cubin/<cubin_file> > <base_name>.sass
```

SASS 输出格式（SM70+ 每条指令两行）：
```
/*0000*/ IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;  /* 0x00000a00ff017624 */
                                                     /* 0x000fd000078e00ff */
```

解析后提取：
- `encoded_instruction[0]` = `"0x00000a00ff017624"`（前 64 位）
- `encoded_instruction[1]` = `"0x000fd000078e00ff"`（后 64 位，包含 control bits）

### 3.3 解析逻辑（来自 `traced_kernel.cc`）

```cpp
void traced_kernel::add_instruction(
    vector<string> instruction_part1,  // ["/*0000*/", "IMAD.MOV.U32", ..., "0x00000a00ff017624"]
    vector<string> instruction_part2,  // ["0x000fd000078e00ff"]
    ...)
{
    vector<string> encoded_instruction;
    encoded_instruction.push_back(instruction_part1.back());  // 前 64 位
    if (m_architecture_version >= 70) {
        encoded_instruction.push_back(instruction_part2[0]);  // 后 64 位
    }

    m_instructions[pc_num] = make_shared<traced_instruction>(
        pc_string, pc_num, op_code, encoded_instruction, ...);
}
```

### 3.4 Control Bits 提取（来自 `control_bits.cc`）

```cpp
control_bits::control_bits(string encoded_instruction_part, int shift) {
    // encoded_instruction_part = "0x000fd000078e00ff"（十六进制字符串）
    unsigned long long num = stoul(encoded_instruction_part, nullptr, 16);
    unsigned long long ctrl = num >> shift;  // shift = 41（SM70+）

    m_stall_count          = (ctrl & 0x0000f) >> 0;   // bits [3:0]，4 位
    m_is_yield             = !((ctrl & 0x00010) >> 4); // bit [4]，取反
    m_id_new_write_barrier = (ctrl & 0x000e0) >> 5;    // bits [7:5]，3 位
    m_id_new_read_barrier  = (ctrl & 0x00700) >> 8;    // bits [10:8]，3 位
    m_wait_barrier_bits    = (ctrl & 0x1f800) >> 11;   // bits [16:11]，6 位

    m_is_new_write_barrier = (m_id_new_write_barrier != 7); // 7 = 哨兵值，无屏障
    m_is_new_read_barrier  = (m_id_new_read_barrier != 7);
}
```

**重要**: 常量 `CCPos_arch_7x_8x = 41`（来自 `traced_constants.h`）是
Volta/Turing/Ampere/Ada 架构的右移量。更老的架构（Maxwell/Pascal）编码不同，
本文档不涵盖。

### 3.5 JSON 存储格式

Control bits 序列化到 `enhanced_execution_info.json`：

```json
{
  "benchmark_name": "bfs-rodinia-2.0-ft",
  "kernels": [
    {
      "kernel_name": "_Z6KernelP4NodePiPbS2_S2_S1_i___0",
      "architecture_version": 75,
      "is_captured_from_binary": true,
      "unique_function_id": 1,
      "instructions": [
        {
          "pc_string_hex": "0000",
          "pc_num_dec": 0,
          "op_code": "IMAD.MOV.U32",
          "encoded_instruction": [
            "0x00000a00ff017624",
            "0x000fe400078e00ff"
          ],
          "control_bits": {
            "stall_count": 2,
            "is_yield": false,
            "is_new_read_barrier": false,
            "is_new_write_barrier": false,
            "id_new_read_barrier": 7,
            "id_new_write_barrier": 7,
            "wait_barrier_bits": 0
          },
          "operands": [...],
          "register_usage": {...}
        }
      ]
    }
  ]
}
```

### 3.6 Tracer 侧你需要做什么

**方案 A（推荐）：使用本仓库中已有的 trace**
- 带 control bits 的示例 trace 在 `exampleTraces/` 中
- 你只需要让模拟器能 **读取** 这些 trace

**方案 B：修改 Accel-Sim tracer**
- 在 tracing 之后添加 `cuobjdump -sass` 提取步骤
- 解析 SASS 输出获取编码指令字节
- 从 encoded_instruction[1] 提取 control bits
- 写入 JSON（enhanced_execution_info.json）
- 这是大量的 tracer 工作

**复现时使用方案 A** — 专注于模拟器侧。

---

## 4. 阶段二：数据结构层 — 存储 Control Bits

### 4.1 新建文件: `control_bits.h` / `control_bits.cc`

在你的 trace 工具目录下创建这些文件。

#### `control_bits.h` — 完整类定义

```cpp
#pragma once
#include <string>

class control_bits {
public:
    // 构造函数: 从十六进制编码的指令字符串中提取 control bits
    // encoded_instruction_part: 十六进制字符串，如 "0x000fd000078e00ff"
    // shift_to_get_control_codes: SM70+ 为 41
    control_bits(std::string encoded_instruction_part, int shift_to_get_control_codes);

    // 默认构造函数（全零，用于反序列化或 PTX 回退）
    control_bits();

    // Getter
    bool get_is_yield();
    int  get_stall_count();
    bool get_is_new_read_barrier();
    bool get_is_new_write_barrier();
    int  get_id_new_read_barrier();
    int  get_id_new_write_barrier();
    int  get_wait_barrier_bits();

    // Setter（用于反序列化）
    void set_is_yield(bool v);
    void set_stall_count(int v);
    void set_is_new_read_barrier(bool v);
    void set_is_new_write_barrier(bool v);
    void set_id_new_read_barrier(int v);
    void set_id_new_write_barrier(int v);
    void set_wait_barrier_bits(int v);

private:
    int  m_stall_count;          // 0-15
    bool m_is_yield;             // true = warp 应让出
    bool m_is_new_read_barrier;  // true = 正在设置读屏障
    bool m_is_new_write_barrier; // true = 正在设置写屏障
    int  m_id_new_read_barrier;  // 0-6（7 = 无）
    int  m_id_new_write_barrier; // 0-6（7 = 无）
    int  m_wait_barrier_bits;    // 6 bit 掩码，表示需要等待的屏障
};
```

#### `control_bits.cc` — 完整实现

```cpp
#include "control_bits.h"

control_bits::control_bits(std::string encoded_instruction_part,
                           int shift_to_get_control_codes) {
    unsigned long long num = std::stoul(encoded_instruction_part, nullptr, 16);
    unsigned long long ctrl = num >> shift_to_get_control_codes;

    m_stall_count          = (ctrl & 0x0000f) >> 0;   // bits [3:0]
    m_is_yield             = !((ctrl & 0x00010) >> 4); // bit [4]，取反
    m_id_new_write_barrier = (ctrl & 0x000e0) >> 5;    // bits [7:5]
    m_id_new_read_barrier  = (ctrl & 0x00700) >> 8;    // bits [10:8]
    m_wait_barrier_bits    = (ctrl & 0x1f800) >> 11;   // bits [16:11]

    m_is_new_write_barrier = (m_id_new_write_barrier != 7);
    m_is_new_read_barrier  = (m_id_new_read_barrier != 7);
}

control_bits::control_bits() {
    m_stall_count = 0;
    m_is_yield = false;
    m_is_new_read_barrier = false;
    m_is_new_write_barrier = false;
    m_id_new_read_barrier = 0;
    m_id_new_write_barrier = 0;
    m_wait_barrier_bits = 0;
}

// ... 所有 getter/setter 都是简单的单行函数 ...
bool control_bits::get_is_yield() { return m_is_yield; }
int  control_bits::get_stall_count() { return m_stall_count; }
bool control_bits::get_is_new_read_barrier() { return m_is_new_read_barrier; }
bool control_bits::get_is_new_write_barrier() { return m_is_new_write_barrier; }
int  control_bits::get_id_new_read_barrier() { return m_id_new_read_barrier; }
int  control_bits::get_id_new_write_barrier() { return m_id_new_write_barrier; }
int  control_bits::get_wait_barrier_bits() { return m_wait_barrier_bits; }
```

### 4.2 将 Control Bits 挂载到 warp_inst_t

在 Accel-Sim 的 `abstract_hardware_model.h` 中，找到 `warp_inst_t` 类并添加：

```cpp
// 在 warp_inst_t 类中（abstract_hardware_model.h）：
// 添加以下新成员和方法：

class warp_inst_t : public inst_t {
public:
    // ... 原有代码 ...

    // 新增: 链接到静态 trace 指令信息（包含 control bits）
    void set_extra_trace_instruction_info(
        std::shared_ptr<traced_instruction> extra_info) {
        m_extra_trace_instruction_info = extra_info;
    }

    traced_instruction& get_extra_trace_instruction_info() const {
        return *m_extra_trace_instruction_info;
    }

    bool has_extra_trace_instruction_info() const {
        return m_extra_trace_instruction_info != nullptr;
    }

    // 新增: 防止在 control stage 重复处理的标志
    bool m_has_perform_control_stage = false;

private:
    // ... 原有成员 ...

    // 新增: 指向静态指令元数据的指针（包含 control_bits）
    std::shared_ptr<traced_instruction> m_extra_trace_instruction_info = nullptr;
};
```

### 4.3 traced_instruction 包装类

你需要一个 `traced_instruction` 类，为每条静态指令持有 control bits。
按 PC 索引存储在静态 trace 元数据中。

```cpp
// traced_instruction.h（为仅复现 control-bit 而简化的版本）
#pragma once
#include <memory>
#include <string>
#include <vector>
#include <cassert>
#include "control_bits.h"

class traced_instruction {
public:
    traced_instruction(std::string pc_string, unsigned pc_num,
                       std::string op_code,
                       std::vector<std::string> encoded_instruction);

    control_bits& get_control_bits() { return *m_control_bits; }

private:
    std::string m_pc_string;
    unsigned int m_pc_num;
    std::string m_op_code;
    std::vector<std::string> m_encoded_instruction; // 2 个十六进制字符串
    std::unique_ptr<control_bits> m_control_bits;
};

// traced_instruction.cc
#define CCPos_arch_7x_8x 41  // SM70+ control bit 提取的移位量

traced_instruction::traced_instruction(
    std::string pc_string, unsigned pc_num, std::string op_code,
    std::vector<std::string> encoded_instruction) {

    m_pc_string = pc_string;
    m_pc_num = pc_num;
    m_op_code = op_code;
    m_encoded_instruction = encoded_instruction;

    assert(encoded_instruction.size() == 2);
    m_control_bits = std::make_unique<control_bits>(
        encoded_instruction[1],   // 第二个 64 位字包含 control bits
        CCPos_arch_7x_8x);       // 右移 41 位
}
```

### 4.4 在 Trace 解析时建立链接

在 trace 解析器中（Accel-Sim 从 protobuf trace 创建 `warp_inst_t` 的地方），
你必须将指令链接到其静态元数据：

```cpp
// 在 trace_driven.cc 或等价文件中，创建 new_inst 之后：
new_inst->set_extra_trace_instruction_info(
    static_trace_info.get_kernel_by_unique_function_id(func_id)
                     .get_instruction_ptr(pc));
```

### 4.5 加载 enhanced_execution_info.json

你需要的代码逻辑：
1. 模拟开始时读取 `enhanced_execution_info.json`
2. 为每个 kernel 的每条指令创建 `traced_instruction` 对象
3. 以 `(kernel_function_id, pc)` 为键索引，供快速查找

JSON 结构见第 3.5 节。使用 RapidJSON 或其他 JSON 解析器。

### 4.6 `is_captured_from_binary` 标志

在 `kernel_info_t`��`abstract_hardware_model.h` 中）添加：

```cpp
class kernel_info_t {
public:
    // ... 原有 ...
    bool is_captured_from_binary = false;  // 新增: 从 trace 元数据中设置
};
```

加载 kernel 元数据时设置此标志：
```cpp
kernel_info->is_captured_from_binary =
    json_kernel["is_captured_from_binary"].GetBool();
```

---

## 5. 阶段三：依赖状态 — Warp 级别的 Barrier/Stall 状态机

### 5.1 总览

每个 warp 需要一个 `Dependency_State` 对象来追踪：
- **stall_counter**: 距 warp 可再次发射还需多少周期（通过右移衰减）
- **yield**: warp 是否正在让出（2 周期计数器）
- **wait_barriers[0..5]**: 6 个屏障计数器（每个范围 0-63）
- **pending_ldgsts**: 待完成的 load/store-global-to-shared 操作计数

### 5.2 新建文件: `warp_dependency_state.h`

```cpp
#pragma once
#include <vector>
#include <cassert>
#include <iostream>
#include <cstdio>

// 前向声明
class shader_core_config;
class shader_core_stats;

// 屏障类型: 读屏障追踪操作数读取，写屏障追踪结果写回
enum Wait_Barrier_Type {
    READ_WAIT_BARRIER,
    WRITE_WAIT_BARRIER
};

// 对屏障的操作
enum Wait_Barrier_Action {
    INCREASE_COUNTER,
    DECREASE_COUNTER
};

// 排队的屏障修改操作
struct Wait_Barrier_Entry_Modifier {
    unsigned int sm_warp_id;
    unsigned int barrier_id;
    Wait_Barrier_Type barrier_type;
    Wait_Barrier_Action barrier_action;
    unsigned long long pc;  // 用于调试

    Wait_Barrier_Entry_Modifier(unsigned int warp, unsigned int bar,
                                Wait_Barrier_Type type, Wait_Barrier_Action action,
                                unsigned long long pc_inst)
        : sm_warp_id(warp), barrier_id(bar), barrier_type(type),
          barrier_action(action), pc(pc_inst) {}
};

// 发射指令前需要检查的屏障条件
struct Wait_Barrier_Checking {
    unsigned int barrier_id;
    unsigned int min_val;  // 屏障计数器必须 <= 此值才能通过

    Wait_Barrier_Checking(unsigned int id, unsigned int min)
        : barrier_id(id), min_val(min) {}
};

// 单个屏障计数器
class Wait_Barrier {
public:
    Wait_Barrier(unsigned int barrier_id)
        : m_barrier_id(barrier_id), m_counter(0) {}

    bool is_ready(unsigned int min_val) {
        return m_counter <= min_val;
    }
    void reset() { m_counter = 0; }
    void decrease_counter() { assert(m_counter > 0); m_counter--; }
    void increase_counter() { assert(m_counter < 63); m_counter++; }
    unsigned int get_counter() { return m_counter; }

private:
    unsigned int m_counter;
    unsigned int m_barrier_id;
};

// 每 warp 的依赖状态
class Dependency_State {
public:
    Dependency_State(const shader_core_config* config,
                     shader_core_stats* stats);

    // 每周期调用: 通过右移（>>= 1，即整数除以2）衰减 stall_counter 和 yield
    // 注意: 右移不是减一！stall=5 需要 3 个周期到 0（5->2->1->0），不是 5 个周期
    void cycle();

    void reset();

    // 指令被发射时调用
    void set_stall_counter(unsigned int stall_counter);
    void set_yield();  // 设置 m_yield = 2

    // 屏障操作
    void action_over_wait_barrier(Wait_Barrier_Entry_Modifier* mod);

    // 发射下一条指令的就绪检查
    bool is_yield_ready();                  // m_yield == 0
    bool is_stall_counter_0();              // m_stall_counter == 0
    bool are_wait_barriers_ready(
        std::vector<Wait_Barrier_Checking> checks);

    // LDGSTS 追踪（用于 LDGDEPBAR 指令）
    void increase_num_pending_ldgsts();
    void decrease_num_pending_ldgsts();
    bool are_ldgsts_pending();

private:
    unsigned int m_yield;            // 只有两种值: 0（就绪）或 2（让出中）
                                     // 衰减: 2->1->0，固定 2 个周期清除
    unsigned int m_stall_counter;    // 0-15（来自 control bits 的 4 位字段）
                                     // 衰减: >>= 1（每周期除以2取整）
                                     // 实际阻塞周期数 = floor(log2(n))+1
    unsigned int m_num_pending_ldgsts;
    std::vector<Wait_Barrier> m_wait_barriers; // 每 warp 6 个屏障
    shader_core_stats* m_stats;
};
```

### 5.3 新建文件: `warp_dependency_state.cc`

```cpp
#include "warp_dependency_state.h"

Dependency_State::Dependency_State(const shader_core_config* config,
                                   shader_core_stats* stats) {
    m_yield = 0;
    m_stall_counter = 0;
    m_num_pending_ldgsts = 0;
    // 创建 6 个屏障（或 config->num_wait_barriers_per_warp 个）
    for (unsigned int i = 0; i < config->num_wait_barriers_per_warp; i++) {
        m_wait_barriers.push_back(Wait_Barrier(i));
    }
    m_stats = stats;
}

void Dependency_State::reset() {
    m_yield = 0;
    m_stall_counter = 0;
    m_num_pending_ldgsts = 0;
    for (auto& b : m_wait_barriers) b.reset();
}

// 关键: 每周期调用。两个计数器都通过右移衰减。
//
// >>= 1 是"右移赋值"运算符，等价于 x = x / 2（整数除法，向下取整）
// 这不是减一！衰减速度是对数级的，不是线性的。
//
// yield 衰减（固定行为，没有可变性）:
//   m_yield 只会被设为 0 或 2，不会有其他值
//   2 (10) -> 1 (01) -> 0 (00)  = 固定 2 个周期清除
//
// stall_counter 衰减（初始值 0-15，来自 control bits）:
//   例: 5 (101) -> 2 (10) -> 1 (01) -> 0 (00) = 3 个周期（不是 5 个）
//   例: 3 (11) -> 1 (01) -> 0 (00) = 2 个周期（不是 3 个）
//   例: 15 (1111) -> 7 (111) -> 3 (11) -> 1 (01) -> 0 = 4 个周期（不是 15 个）
//   规律: stall_count n 的实际阻塞周期 = floor(log2(n)) + 1
//   所以 4 位字段（0-15）只能编��� 0-4 个实际阻塞周期
//
// 完整映射表见附录第 9.1 节。
void Dependency_State::cycle() {
    m_yield >>= 1;
    m_stall_counter >>= 1;
}

void Dependency_State::set_yield() {
    // yield 没有"强度"概念。它只有开/关。
    // 设为 2（二进制 10）是一个技巧：经过 2 次 >>= 1 后��动变为 0。
    // 这实现了"让出 2 个周期后自动恢复"的行为。
    m_yield = 2;
}

void Dependency_State::set_stall_counter(unsigned int stall_counter) {
    m_stall_counter = stall_counter;
}

void Dependency_State::action_over_wait_barrier(
    Wait_Barrier_Entry_Modifier* mod) {
    if (mod->barrier_action == INCREASE_COUNTER) {
        m_wait_barriers[mod->barrier_id].increase_counter();
    } else if (mod->barrier_action == DECREASE_COUNTER) {
        m_wait_barriers[mod->barrier_id].decrease_counter();
    } else {
        std::cerr << "Error: Unknown barrier action" << std::endl;
        abort();
    }
}

bool Dependency_State::is_yield_ready() {
    return m_yield == 0;
}

bool Dependency_State::is_stall_counter_0() {
    return m_stall_counter == 0;
}

bool Dependency_State::are_wait_barriers_ready(
    std::vector<Wait_Barrier_Checking> checks) {
    for (auto& chk : checks) {
        if (!m_wait_barriers[chk.barrier_id].is_ready(chk.min_val)) {
            return false;
        }
    }
    return true;
}

void Dependency_State::increase_num_pending_ldgsts() { m_num_pending_ldgsts++; }
void Dependency_State::decrease_num_pending_ldgsts() {
    assert(m_num_pending_ldgsts > 0);
    m_num_pending_ldgsts--;
}
bool Dependency_State::are_ldgsts_pending() { return m_num_pending_ldgsts != 0; }
```

### 5.4 将 Dependency_State 挂载到每个 Warp

在 `shd_warp_t`（shader.h）中添加：

```cpp
class shd_warp_t {
public:
    // ... 原有 ...

    // 新增: Control bit 依赖状态
    Dependency_State* get_dependency_state() { return m_dependency_state; }

private:
    // ... 原有 ...
    Dependency_State* m_dependency_state;  // 新增: 每 warp 分配
};
```

在构造函数或创建 warp 的地方初始化：
```cpp
m_dependency_state = new Dependency_State(config, stats);
```

---

## 6. 阶段四：调度器集成 — 消费 Control Bits

这是修改的**核心**。共有 4 个集成点：

### 6.1 集成点 1: 发射阶段 — 发射前检查

在 warp 调度器的发射逻辑中（决定下一个发射哪个 warp 的地方），
在 scoreboard 检查旁边（或替代它）添加 control-bit 检查。

**原版 Accel-Sim 中的位置**: `scheduler_unit::cycle()`（`shader.cc`）

```
修改前（原版 Accel-Sim）:
  for each warp in priority_order:
      if scoreboard->checkCollision(warp_id, inst) == false:
          issue_warp(inst)

修改后（带 control bits）:
  for each warp in priority_order:
      if use_traditional_scoreboarding:
          can_issue = !scoreboard->checkCollision(warp_id, inst)
      else:
          can_issue = dependency_state->is_stall_counter_0()
                   && dependency_state->is_yield_ready()
                   && are_wait_barriers_ready(inst)
      if can_issue:
          issue_warp(inst)
```

**详细伪代码**（对应 remodeled subcore.cc:389-436）：

```cpp
// 在你的调度器的 issue/cycle 函数中：
bool use_traditional_scoreboarding =
    !warp->get_kernel_info()->is_captured_from_binary ||
    config->is_remodeling_scoreboarding_enabled ||
    !config->is_trace_mode;

bool are_traditional_scoreboards_ready = true;
bool is_stall_counter_0 = true;
bool are_wait_barriers_ready = true;
bool is_not_yield = true;

if (use_traditional_scoreboarding) {
    // 原始 Accel-Sim 路径: 检查寄存器级 scoreboard
    are_traditional_scoreboards_ready =
        !(scoreboard->checkCollision(warp_id, inst) ||
          scoreboard_WAR->checkCollision(warp_id, inst));  // WAR（如果你有的话）
} else {
    // 新增: Control bit 路径
    is_stall_counter_0 =
        warp->get_dependency_state()->is_stall_counter_0();
    is_not_yield =
        warp->get_dependency_state()->is_yield_ready();

    // 从 control bits 检查 wait barriers
    int wait_mask = inst->get_extra_trace_instruction_info()
                        .get_control_bits()
                        .get_wait_barrier_bits();
    std::bitset<6> mask(wait_mask);
    std::vector<Wait_Barrier_Checking> checks;
    for (unsigned i = 0; i < 6; i++) {
        if (mask[i]) {
            checks.push_back(Wait_Barrier_Checking(i, 0));
        }
    }
    are_wait_barriers_ready =
        warp->get_dependency_state()->are_wait_barriers_ready(checks);
}

bool can_issue =
    is_not_yield &&
    is_stall_counter_0 &&
    are_wait_barriers_ready &&
    are_traditional_scoreboards_ready &&
    /* 其他现有检查: FU 可用, 未在程序员屏障等待, 等等 */;
```

### 6.2 集成点 2: issue_warp — 发射后设置 Stall/Yield

当指令成功发射后，应用其 control bits。

**原版 Accel-Sim 中的位置**: `shader_core_ctx::issue_warp()`（`shader.cc`）

```cpp
void shader_core_ctx::issue_warp(/*...*/) {
    // ... 原有发射逻辑 ...

    bool use_traditional_scoreboarding = /* 同上三条件检查 */;

    if (use_traditional_scoreboarding) {
        // 原始: 在 scoreboard 中预留寄存器
        m_scoreboard->reserveRegisters(*pipe_reg);
    } else {
        // 新增: 在 warp 上设置 control bit ���态
        bool is_yield = pipe_reg->get_extra_trace_instruction_info()
                            .get_control_bits().get_is_yield();
        unsigned int stall_count = pipe_reg->get_extra_trace_instruction_info()
                                       .get_control_bits().get_stall_count();

        if (is_yield) {
            m_warp[warp_id]->get_dependency_state()->set_yield();
            // 特殊情况: yield + stall=0 -> 使用配置的默认值
            if (stall_count == 0) {
                stall_count = m_config->num_stall_cycles_wait_after_bits_stall_0_and_yield;
            }
        }
        m_warp[warp_id]->get_dependency_state()->set_stall_counter(stall_count);
    }
}
```

### 6.3 集成点 3: Control Stage — 注册屏障

在发射之后、执行之前，处理屏障注册。
可以作为新的流水线阶段添加，或集成到现有阶段中。

```cpp
// 当指令进入发射后的 "control" 或 "decode" 阶段时：
void process_control_bits(warp_inst_t* inst, SM* sm) {
    if (inst->m_has_perform_control_stage) return;  // 已处理过

    bool use_control_bits =
        config->is_trace_mode &&
        inst->get_kernel_info()->is_captured_from_binary &&
        !config->is_remodeling_scoreboarding_enabled;

    if (use_control_bits) {
        control_bits& cb = inst->get_extra_trace_instruction_info().get_control_bits();

        // 如果此指令设置了读屏障，递增该屏障的计数器
        if (cb.get_is_new_read_barrier()) {
            sm->add_pending_wait_barrier_increment(
                inst, READ_WAIT_BARRIER, cb.get_id_new_read_barrier());
        }

        // 如果此指令设置了写屏障，递增该屏障的计数器
        if (cb.get_is_new_write_barrier()) {
            sm->add_pending_wait_barrier_increment(
                inst, WRITE_WAIT_BARRIER, cb.get_id_new_write_barrier());
        }
    }

    inst->m_has_perform_control_stage = true;
}
```

**屏障递增的含义**: "此指令已被分派，其结果尚不可用。任何在 wait_barrier_mask
中包含此屏障的后续指令都必须等待。"

### 6.4 集成点 4: 指令完成 — 释放屏障

当指令执行完成时，释放其屏障。

**读屏障释放**: 当操作数已从寄存器文件读取完成时。

```cpp
// 在功能单元的操作数读取完成处理器中：
void release_read_barrier(warp_inst_t* inst, SM* sm) {
    if (/* 使用 control bits, 而非 scoreboard */) {
        control_bits& cb = inst->get_extra_trace_instruction_info().get_control_bits();
        if (cb.get_is_new_read_barrier()) {
            sm->add_pending_wait_barrier_decrement(
                inst, READ_WAIT_BARRIER, cb.get_id_new_read_barrier());
        }
    }
}
```

**写屏障释放**: 当指令的结果已写回时。

```cpp
// 在指令退休/写回处理器中：
void release_write_barrier(warp_inst_t* inst, SM* sm) {
    if (/* 使用 control bits, 而非 scoreboard */) {
        control_bits& cb = inst->get_extra_trace_instruction_info().get_control_bits();
        if (cb.get_is_new_write_barrier()) {
            sm->add_pending_wait_barrier_decrement(
                inst, WRITE_WAIT_BARRIER, cb.get_id_new_write_barrier());
        }
    }
}
```

### 6.5 屏障队列处理

屏障的递增和递减被 **入队** 后在每个 SM 周期结束时统一处理。
这样可以防止排序问题。

```cpp
// 在你的 SM/shader_core 类中添加：
std::stack<Wait_Barrier_Entry_Modifier> m_pending_wait_barrier_increments;
std::stack<Wait_Barrier_Entry_Modifier> m_pending_wait_barrier_decrements;

void add_pending_wait_barrier_increment(warp_inst_t* inst,
                                        Wait_Barrier_Type type,
                                        unsigned int barrier_id) {
    m_pending_wait_barrier_increments.push(
        Wait_Barrier_Entry_Modifier(inst->warp_id(), barrier_id,
                                    type, INCREASE_COUNTER, inst->pc));
}

void add_pending_wait_barrier_decrement(warp_inst_t* inst,
                                        Wait_Barrier_Type type,
                                        unsigned int barrier_id) {
    m_pending_wait_barrier_decrements.push(
        Wait_Barrier_Entry_Modifier(inst->warp_id(), barrier_id,
                                    type, DECREASE_COUNTER, inst->pc));
}

// 在每个 SM 周期结束时调用：
void consume_pending_wait_barrier_actions(
    std::stack<Wait_Barrier_Entry_Modifier>& actions) {
    while (!actions.empty()) {
        Wait_Barrier_Entry_Modifier action = actions.top();
        m_warp[action.sm_warp_id]->get_dependency_state()
            ->action_over_wait_barrier(&action);
        actions.pop();
    }
}

// 在你的 SM cycle() 函数中，在结尾处：
void SM::cycle() {
    // ... 所有 subcore/流水线 cycle ...

    // 处理屏障操作: 先递增，再递减
    consume_pending_wait_barrier_actions(m_pending_wait_barrier_increments);
    consume_pending_wait_barrier_actions(m_pending_wait_barrier_decrements);
}
```

### 6.6 Stall/Yield 的每周期衰减

在 warp 状态更新中（每周期调用，在发射检查之前）：

```cpp
// 在你的调度器的每周期更新中：
void modify_warp_state() {
    for (auto* warp : all_warps) {
        warp->get_dependency_state()->cycle();
        // cycle() 执行: m_yield >>= 1; m_stall_counter >>= 1;
    }
}
```

**关键**: `modify_warp_state()` 必须在同一周期中 issue 检查 **之前** 调用。
remodeled 模拟器的 subcore.cc 中每周期执行顺序为：

```
每个 subcore 内每周期的执行顺序：
1. writeback()
2. execute()
3. read_rf()
4. allocate()
5. control_stage()      <-- 屏障递增/递减在此排队
6. issue()              <-- 在 issue() 开头调用 modify_warp_state()
                            然后检查 stall/yield/barriers
7. decode()
8. fetch()
```

---

## 7. 阶段五：配置参数与模式切换

### 7.1 新配置参数

在 `shader_core_config`（`shader.h` 中）添加：

```cpp
class shader_core_config {
public:
    // ... 原有 ...

    // 新增: Control bit 配置
    bool is_remodeling_scoreboarding_enabled;  // 即使有 trace 也强制使用 scoreboard
    unsigned int num_wait_barriers_per_warp;   // 每 warp 的屏障数（默认: 6）
    unsigned int num_stall_cycles_wait_after_bits_stall_0_and_yield;  // yield+stall=0 时的默认 stall
};
```

### 7.2 在 gpu-sim.cc 中注册选项

```cpp
// 在你的选项注册代码中（gpu-sim.cc）：

option_parser_register(opp, "-is_remodeling_scoreboarding_enabled", OPT_BOOL,
    &is_remodeling_scoreboarding_enabled,
    "If enabled, use scoreboards for dependency checking even with traced binaries. "
    "If disabled (default), use control bits from trace.",
    "0");  // 默认: 0（禁用 = 使用 control bits）

option_parser_register(opp, "-num_wait_barriers_per_warp", OPT_UINT32,
    &num_wait_barriers_per_warp,
    "Number of wait barriers per warp. NVIDIA Volta/Turing/Ampere have 6.",
    "6");  // 默认: 6

option_parser_register(opp, "-num_stall_cycles_wait_after_bits_stall_0_and_yield",
    OPT_UINT32,
    &num_stall_cycles_wait_after_bits_stall_0_and_yield,
    "Stall cycles when instruction has stall=0 and yield=true.",
    "0");  // 默认: 0, 但 RTX A6000 使用 46
```

### 7.3 各架构的配置文件值

RTX A6000 (SM86):
```
-is_remodeling_scoreboarding_enabled 0
-num_wait_barriers_per_warp 6
-num_stall_cycles_wait_after_bits_stall_0_and_yield 46
```

RTX 3080 (SM86):
```
-is_remodeling_scoreboarding_enabled 0
-num_wait_barriers_per_warp 6
-num_stall_cycles_wait_after_bits_stall_0_and_yield 46
```

RTX 2080 Ti (SM75):
```
-is_remodeling_scoreboarding_enabled 0
-num_wait_barriers_per_warp 6
-num_stall_cycles_wait_after_bits_stall_0_and_yield 46
```

> 注意: `num_stall_cycles_wait_after_bits_stall_0_and_yield` 的值 46 由
> MICRO 2025 论文作者通过经验调优确定。它代表编译器编码 stall=0+yield=true
> 时的预期行为，实际上意味着"等待某个慢操作完成"。

---

## 8. 阶段六：测试与验证

### 8.1 测试计划

1. **编译测试**: 用 control bit 代码构建模拟器，确认无编译错误
2. **冒烟测试**: 用一个 benchmark（如 Rodinia 2.0 的 BFS）分别跑两种模式：
   - `-is_remodeling_scoreboarding_enabled 1`（旧 Accel-Sim 行为）
   - `-is_remodeling_scoreboarding_enabled 0`（新 control bit 行为）
3. **精度测试**: 比较模拟周期数 vs 真实 GPU 周期数
4. **套件测试**: 运行完整 Rodinia 2.0 套件并计算 APE

### 8.2 预期结果

| Benchmark 套件 | Scoreboard APE | Control Bit APE |
|---------------|---------------|----------------|
| Rodinia 2.0   | ~30-40%       | ~3-5%          |
| Parboil       | ~30-40%       | ~7-20%         |
| Polybench     | ~30-40%       | ~5-15%         |

### 8.3 如何运行

```bash
# 构建
source gpu-simulator/setup_environment_no_git.sh
make -j -C gpu-simulator/

# 运行单个 benchmark
./gpu-simulator/bin/release/accel-sim.out \
    -trace ./exampleTraces/rodinia2/12.8/bfs-rodinia-2.0-ft/.../traces/dynamic_trace.pb \
    -config ./gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM86_RTX3080/gpgpusim.config \
    -config ./gpu-simulator/configs/tested-cfgs/SM86_RTX3080/trace.config

# 运行完整套件
./util/job_launching/run_simulations.py \
    -B rodinia_2.0-ft \
    -C SM86_RTX3080 \
    -T ./exampleTraces/rodinia2/12.8/ \
    -N control_bit_test

# 收集统计数据
./util/job_launching/get_stats.py -N control_bit_test | tee stats.csv
```

### 8.4 验证清单

- [ ] 使用 `-is_remodeling_scoreboarding_enabled 1` 时，行为匹配原版 Accel-Sim
- [ ] 使用 `-is_remodeling_scoreboarding_enabled 0` 时，IPC 发生变化（应更准确）
- [ ] 屏障计数器无 assert 失败（0 <= counter <= 63）
- [ ] stall_counter 不超过 62（由 set_stall_counter 中的 assert 检查）
- [ ] 每次屏障递增都有对应的递减（无计数器泄漏）
- [ ] yield 标志始终在 2 个周期内衰减到 0

---

## 9. 附录：Stall Counter 衰减数学

### 9.1 右移衰减表

stall counter 使用 `>>= 1`（右位移）每周期衰减，**不是减一（--）**。

`>>= 1` 的含义：把数字的二进制表示向右移一位，最右边的位丢弃。
等价于 `x = x / 2`（整数除法，向下取整）。

**为什么不用减一？** 这是论文作者对 NVIDIA 硬件的建模选择。
编译器（ptxas）在生成 stall 值时已知道这个编码规则，
所以 trace 中的值已经过校准。

给定初始值对应的实际 stall 周期数：

```
stall_count | 二进制 | 达到 0 的周期数 | 衰减序列
----------- | ------ | --------------- | ----------------
     0      |    0   |        0        | 0
     1      |    1   |        1        | 1 -> 0
     2      |   10   |        2        | 2 -> 1 -> 0
     3      |   11   |        2        | 3 -> 1 -> 0
     4      |  100   |        3        | 4 -> 2 -> 1 -> 0
     5      |  101   |        3        | 5 -> 2 -> 1 -> 0
     6      |  110   |        3        | 6 -> 3 -> 1 -> 0
     7      |  111   |        3        | 7 -> 3 -> 1 -> 0
     8      | 1000   |        4        | 8 -> 4 -> 2 -> 1 -> 0
     9      | 1001   |        4        | 9 -> 4 -> 2 -> 1 -> 0
    10      | 1010   |        4        | 10 -> 5 -> 2 -> 1 -> 0
    11      | 1011   |        4        | 11 -> 5 -> 2 -> 1 -> 0
    12      | 1100   |        4        | 12 -> 6 -> 3 -> 1 -> 0
    13      | 1101   |        4        | 13 -> 6 -> 3 -> 1 -> 0
    14      | 1110   |        4        | 14 -> 7 -> 3 -> 1 -> 0
    15      | 1111   |        4        | 15 -> 7 -> 3 -> 1 -> 0
```

**公式**: 对于 stall_count `n > 0`，达到 0 的周期数 = `floor(log2(n)) + 1`

简单理解: **数多少位二进制就是多少个周期。**
- 1 位数 (1) -> 1 周期
- 2 位数 (2-3) -> 2 周期
- 3 位数 (4-7) -> 3 周期
- 4 位数 (8-15) -> 4 周期

所以 4 位的 stall 字段（值 0-15）实际只能表示 **0-4 个阻塞周期**。
映射不是线性的：stall_count=3 和 stall_count=2 都是 2 个周期。
编译器了解这种编码，所以 trace 中的 stall 值是已校准的。

### 9.2 Yield 衰减

Yield 与 stall 不同：**yield 没有可变的值，它只是一个开关。**

代码中 `set_yield()` 固定设 `m_yield = 2`，这是一个实现技巧：
- 不用额外的 bool 标志 + 计数器
- 只用一个整数 + 同一个 `>>= 1` 操作就实现了"2 周期后自动清除"

```
周期 0（发射时）: set_yield() -> m_yield = 2 (二进制 10)
周期 1: cycle() -> m_yield = 2 >> 1 = 1 (二进制 01) -> 不为 0，阻塞
周期 2: cycle() -> m_yield = 1 >> 1 = 0 (二进制 00) -> 等于 0，就绪！
```

yield 始终恰好需要 2 个周期清除。这代表 warp 让出调度权 2 个周期，
让调度器有机会切换到其他 warp 执行。

### 9.3 时序图示例

```
周期:      |  T  | T+1 | T+2 | T+3 | T+4 |
-----------|-----|-----|-----|-----|-----|
动作:      |发射 |     |     |     |发射 |
           |     |     |     |     |下条 |
stall(5):  |  5  |  2  |  1  |  0  | new |
yield:     |  2  |  1  |  0  |  0  | new |
可发射:    | 否  | 否  | 否  | 是  |     |
```

在此示例中：
- 周期 T: 指令以 stall_count=5, yield=true 发射
- modify_warp_state() 每周期右移两者
- stall 需要 3 个周期（5->2->1->0）
- yield 需要 2 个周期（2->1->0）
- 两者必须同时为 0：在 T+3 发生
- 下一条指令可在 T+3 发射

---

## 需创建/修改的所有文件汇总

### 新建文件（从零创建）：
| 文件 | 行数 | 用途 |
|------|------|------|
| `control_bits.h` | ~50 | Control bits 类定义 |
| `control_bits.cc` | ~170 | Control bits 解析和序列化 |
| `warp_dependency_state.h` | ~130 | Dependency_State + Wait_Barrier 类 |
| `warp_dependency_state.cc` | ~160 | 依赖状态实现 |

### 修改文件（在现有 Accel-Sim 上添加）：
| 文件 | 修改内容 | 描述 |
|------|----------|------|
| `abstract_hardware_model.h` | 在 `warp_inst_t` 中添加 | `m_extra_trace_instruction_info`, `m_has_perform_control_stage` |
| `abstract_hardware_model.h` | 在 `kernel_info_t` 中添加 | `is_captured_from_binary` 标志 |
| `shader.h` | 在 `shd_warp_t` 中添加 | `get_dependency_state()`, `m_dependency_state` |
| `shader.h` | 在 `shader_core_config` 中添加 | 3 个新配置参数 |
| `shader.cc` | 修改 `issue_warp()` | 发射后添加 control-bit stall/yield 设置 |
| `shader.cc` | 修改调度器 `cycle()` | 在发射决策中添加 control-bit 检查 |
| `shader.cc` | 在 SM cycle 中添加 | 屏障队列处理, warp 状态衰减 |
| `gpu-sim.cc` | 添加选项注册 | 3 个新命令行选项 |
| `trace_driven.cc` | 在指令解析中添加 | `set_extra_trace_instruction_info()` 调用 |
| 配置文件 | 添加新参数 | 各架构的 control bit 配置值 |

### 需要的 Trace 文件：
- 包含每条指令每个 kernel 的 control bits 的 `enhanced_execution_info.json`
- （可使用本仓库 exampleTraces/ 目录中的现有 trace）
