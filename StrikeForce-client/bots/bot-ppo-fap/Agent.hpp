/*
MIT License

Copyright (c) 2025 bistoyek21 R.I.C.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/

//g++ -std=c++17 main.cpp -o app -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lsfml-graphics -lsfml-window -lsfml-system && ./app
// Add -lws2_32 on Windows

#include "Modules.hpp"          // PlayerPolicyNet, ValueNet, TORCH_MODULE etc.

const std::string bot_code = "bot-ppo-fap", backup_path = "bots/bot-ppo-fap/backup";

// MASK1:
std::tuple<int, int, int> bc_inference(torch::Tensor logits, torch::Tensor state) { //+xeawsd
    auto d = state.sizes();
    auto logits_clone = logits.clone().detach();
    auto probs = torch::softmax(logits_clone, -1);
    int raw_argmax = probs.argmax().item<int>();

    int dx1[4] = {1, 0, -1, 0}, dy1[4] = {0, 1, 0, -1}, dx2[4] = {0, -1, 1, 0}, dy2[4] = {-1, 0, 0, 1};

    int failure_type = -1; // -1: no failure, 0: wall collision, 1: adjacne enemies, 2: flank enemies
    int success_type = -1;
    int not_failed = false;

    for (int i = 0; i < 4; ++i) {
        auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
        for (int j = 0; j < 3; ++j)
            if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0)
                if (w != 0) {
                    if(raw_argmax == 1)
                        failure_type = -1, success_type = 1, not_failed = true;
                    if (raw_argmax != 1 && !not_failed)
                        failure_type = 1;
                }
    }

    if (failure_type == -1)
        for (int i = 0; i < 4; ++i) {
           auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
            for (int j = 0; j < 3; ++j)
                if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0)
                    if (!w) {
                        if(raw_argmax == 2)
                            failure_type = -1, success_type = 2, not_failed = true;
                        if (raw_argmax != 2 && !not_failed)
                            failure_type = 2;
                    }
        }

    
    if (failure_type == -1) {
        bool happened = false;
        for (int i = 0; i < 4; ++i)
            if (state[0][15][d[2] / 2 + dx2[i]][d[3] / 2 + dy2[i]].item<double>() == 0){
                if(raw_argmax == 3 + i)
                    failure_type = 0;
                happened = true;
            }
        if (failure_type == -1 && happened && success_type == -1)
            success_type = 0;
    }

    probs[0][0] *= 0;
    probs[0][1] *= 0; // this line is optional (trade off consistancy vs kill-rate) [1]
    int c = 0;
    for (int i = 0; i < 4; ++i) {
        auto w = state[0][20 + i][d[2] / 2][d[3] / 2].item<double>();
        for (int j = 0; j < 3; ++j)
            if (state[0][8 + j][d[2] / 2 + dx1[i]][d[3] / 2 + dy1[i]].item<double>() != 0) {
                if (w != 0)
                    return {1, failure_type, success_type};
                c = 1;
            }
    }
    probs[0][2] *= c; // this line is optional (trade off consistancy vs kill-rate) [1.1]
    for (int i = 0; i < 4; ++i)
        if (state[0][15][d[2] / 2 + dx2[i]][d[3] / 2 + dy2[i]].item<double>() == 0)
                probs[0][3 + i] *= 0;
    probs = probs / probs.sum();
    return {probs.argmax().item<int>(), failure_type, success_type};
}

class Agent {
public:
    Agent(bool training = true,
          int T = 100000,
          const std::string &model_dir = backup_path)
        : training_(training),
          T_(T),
          model_dir_(model_dir)
    {
        prev_action_ = torch::tensor({5}, torch::kLong);
        
        // 0. Load Anchor
        anchor_ = PlayerPolicyNet();

        // 1. Load model
        model_ = PlayerPolicyNet();
        value_ = ValueNet();
        
        if (!std::filesystem::exists(model_dir_ + "/anchor.pt")) {
            std::cout << "WARNING THERE IS NO ANCHOR!\npress space to continue" << std::endl;
            while(getch() != ' ');
        }

        if (!model_dir_.empty()) {
            if (std::filesystem::exists(model_dir_)) {
                if (std::filesystem::exists(model_dir_ + "/model.pt"))
                    torch::load(model_, model_dir_ + "/model.pt");
                if (std::filesystem::exists(model_dir_ + "/value.pt"))
                    torch::load(value_, model_dir_ + "/value.pt");
                if (std::filesystem::exists(model_dir_ + "/anchor.pt"))
                    torch::load(anchor_, model_dir_ + "/anchor.pt");
                 log_file_.open(model_dir_ + "/agent_log.log", std::ios::app);
            } else {
                std::filesystem::create_directories(model_dir_);
                log_file_.open(model_dir_ + "/agent_log.log", std::ios::app);
            }
        }

        model_->to(torch::kCPU);
        value_->to(torch::kCPU);

        anchor_->to(torch::kCPU);

        std::vector<torch::Tensor> params;
        for (auto& p : model_->parameters()) params.push_back(p);
        for (auto& p : value_->parameters()) params.push_back(p);
        optimizer_ = std::make_unique<torch::optim::AdamW>(
        params, torch::optim::AdamWOptions(1e-3).weight_decay(1e-4));
        
        if (!model_dir_.empty() && std::filesystem::exists(model_dir_ + "/optimizer.pt"))
            torch::load(*optimizer_, model_dir_ + "/optimizer.pt");
        
        log("=========\nAgent parameters: " + std::to_string(param_count()));
        
        log("Training       : " + std::to_string(training_));
        log("T              : " + std::to_string(T_));
        log("Model path     : " + model_dir_ + "/model.pt");
        log("Dataset dir    : " + dataset_dir_);
        log("Next episode   : " + std::to_string(episode_count_));
        
        // always eval – no training gradients needed
        auto dummy = torch::zeros({1, num_channels_, grid_size_, grid_size_});
        model_->forward(dummy, prev_action_);
        model_->reset_memory();

        anchor_->forward(dummy, prev_action_);
        anchor_->reset_memory();
        
        freq_ = torch::zeros({num_actions_});

        timer_ = time(0);
    }

    ~Agent() {
        if (2048 < episode_states_.size()) {
            T_ = episode_states_.size();
            log(training_);
            log("Final Batch:\n--------------");
            train();
        }
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Total Actions        : " + std::to_string(total_actions));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Overall Failures     : " + std::to_string(overalls_failures));
        log("Wall Collisions   (-): " + std::to_string(failures[0]));
        log("Adjancent Enemies (-): " + std::to_string(failures[1]));
        log("Flanking Enemies  (-): " + std::to_string(failures[2]));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log("Overall Success      : " + std::to_string(overalls_success));
        log("Wall Collisions   (+): " + std::to_string(success[0]));
        log("Adjancent Enemies (+): " + std::to_string(success[1]));
        log("Flanking Enemies  (+): " + std::to_string(success[2]));
        log("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~");
        log_file_.close();
    }

    // ---------------------------------------------------------------
    //  predict – called every environment step
    // ---------------------------------------------------------------
    int predict(const std::vector<float>& obs) {
        auto state = torch::tensor(obs, torch::kFloat32).view({1, num_channels_, grid_size_, grid_size_});

        // Store state for episode saving (if data gathering is on)
        if (training_)
            episode_states_.push_back(state.clone());

        // After warm‑up, behaviour depends on inference_mode_
        {
            // Model decides
            torch::NoGradGuard no_grad;
            auto out = model_->forward(state, prev_action_);
            auto logits = out[1];                     // [1, num_actions_]
            auto probs = torch::softmax(logits, 1);
            
            auto [action, failure_type, success_type] = bc_inference(logits, state);

            if (failure_type != -1) 
                ++failures[failure_type], ++overalls_failures;
            if (success_type != -1)
                ++success[success_type], ++overalls_success;
            ++total_actions;

            return action;
        }

        return 0;
    }

    // ---------------------------------------------------------------
    //  update – called after the action is actually executed
    // ---------------------------------------------------------------
    void update(int action, bool imitate) {
        
        if(action < 0 || num_actions_ <= action)
            action = 0;
        
        // Update state for next step (always needed)
        prev_action_ = torch::tensor({action}, torch::kLong);

        freq_[action] += 1;

        if (training_) {
            episode_rewards_.push_back(get_reward());
            episode_actions_.push_back(action);
            // When the buffer fills up to T_, a full episode is complete
            if (episode_actions_.size() == T_) {
                train();
                cnt_warm_up_ = 0;
                warmup_finished_ = false;
            }
        }
    }

    // ---------------------------------------------------------------
    //  is_manual – tells the environment whether to listen to human input
    // ---------------------------------------------------------------
    bool is_manual() {return flip_; }

    bool flip() {flip_ ^= 1; return true;}

    bool in_training() { return training_; }

    void get_sit(const std::vector<float> &sit) {
        swap(sits_[0], sits_[1]);
        sits_[0] = sit;
    }

private:
    double get_reward() {
        if (sits_[0].empty() || sits_[1].empty())
            return 0.0;
        if (sits_[1][11] < sits_[0][11])
            return 1.0;
        std::vector<double> coef = {10, 10, 10};
        std::vector<int> idx = {18, 26, 24};
        std::vector<int> s = {1, -1};
        double beta = 1, res = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 2; ++j) {
                if (5 < sits_[j][idx[i]]) {
                    double comp = 10 - 10 * std::exp(beta * (1 - sits_[j][idx[i]] / 5.0));
                    res += coef[i] * s[j] * comp;
                }
                else
                    res += coef[i] * s[j] * sits_[j][idx[i]];
            }
        
        res = std::max(res, -1.0);
        res = std::min(res, 1.0);
        return res;
    }

    void train() {
        std::vector<double> rets(T_ + 1, 0.0);
        double sum = 0, pw = 1;

        for (int64_t t = T_ - 1; t >= 0; --t)
            rets[t] = episode_rewards_[t] + gamma_ * rets[t + 1];

        for (int64_t t = 0; t < (model_->PRED_HEADS); ++t)
            sum += pw, pw *= gamma_fap_;

        double m = 0, v = 0;
        for (double x : rets) m += x;
        m /= T_;
        for (double x : rets) v += (x - m) * (x - m);
        double s = std::sqrt(v / std::max<int64_t>(1, T_ - 1)) + 1e-8;

        model_->zero_grad();
        value_->zero_grad();

        model_->reset_memory();
        anchor_->reset_memory();
        
        prev_action_ = torch::tensor({5}, torch::kLong);
        double total_loss = 0.0;

        double total_policy_loss = 0.0, total_value_loss = 0.0, total_kl_loss = 0.0;

        int M = 130;

        for (int64_t t = 0; t < T_ - M; ++t) {
            auto out       = model_->forward(episode_states_[t], prev_action_);
            auto logits    = out[1];
            auto log_probs = torch::log_softmax(logits, -1);
            auto logp_a    = log_probs[0][episode_actions_[t]];

            auto values = value_->forward(out[2], out[3]);
            auto V      = values.back();          // scalar value

            auto ret = torch::tensor((rets[t] - m) / s, torch::kFloat32);
            auto adv = ret - V.detach();

            torch::Tensor policy_loss = torch::zeros({}), value_loss = torch::zeros({}), kl_loss = torch::zeros({});

            policy_loss = -logp_a * adv;
            value_loss  = (V - ret).pow(2);
            
            std::vector<torch::Tensor> anc_out;

            {
                torch::NoGradGuard no_grad;
                anc_out = anchor_->forward(episode_states_[t], prev_action_);
            }
            
            auto agg_q = torch::log_softmax(anc_out[1], -1);

            kl_loss = (torch::exp(log_probs) * (log_probs - agg_q)).sum();

            for (int64_t i = 0; i < (model_->PRED_HEADS); ++i) {
                int64_t ti = t + i;
                double w = std::pow(gamma_fap_, (double)i) / sum;

                auto logits_i = out[0][0][i].unsqueeze(0);        // [1, N_ACTIONS]
                auto log_probs_i = torch::log_softmax(logits_i, -1);
                auto logp_i   = log_probs_i[0][episode_actions_[ti]];

                auto Vi    = values[i];
                auto ret_i = torch::tensor((rets[ti] - m) / s, torch::kFloat32);
                auto adv_i = ret_i - Vi.detach();

                policy_loss = policy_loss + w * (-logp_i) * adv_i;
                    
                value_loss  = value_loss  + w * (Vi - ret_i).pow(2);

                auto bb_q = torch::log_softmax(anc_out[0][0][i].unsqueeze(0), -1);

                kl_loss = kl_loss + w * (torch::exp(log_probs_i) * (log_probs_i - bb_q)).sum();
            }

            auto loss = (policy_loss + 0.5 * value_loss + 6 * kl_loss).view({1});

            loss.backward();
            total_loss += loss.item<double>();

            total_policy_loss   += policy_loss.item<double>();
            total_value_loss    += value_loss.item<double>();
            total_kl_loss       += kl_loss.item<double>();
            
            prev_action_ = torch::tensor({episode_actions_[t]}, torch::kLong);
        }

        total_loss          /= T_;
        total_policy_loss   /= T_;
        total_value_loss    /= T_;
        total_kl_loss       /= T_;

        std::vector<torch::Tensor> params;

        for (auto& p: model_->parameters())
            params.push_back(p);
        for (auto& p: value_->parameters())
            params.push_back(p);

        for (auto& p : params)
            if (p.grad().defined())
                p.mutable_grad() = p.grad().clone().detach() / T_;        

        torch::nn::utils::clip_grad_norm_(params, 1.0);

        optimizer_->step();
        
        model_->zero_grad();
        value_->zero_grad();

        // save checkpoint
        try {
            torch::save(model_,     model_dir_ + "/model.pt");
            torch::save(value_,     model_dir_ + "/value.pt");
            torch::save(*optimizer_, model_dir_ + "/optimizer.pt");
        } catch (...) {}
        
        log("Episode " + std::to_string(episode_count_) +
            " | T=" + std::to_string(T_) +
            " | avg_loss=" + std::to_string(total_loss) + 
            " | E[rew]  =" + std::to_string(m) +
            " | std(rew)=" + std::to_string(s)
        );
        log("Policy  = " + std::to_string(total_policy_loss) + 
            " | Value   = " + std::to_string(total_value_loss) +
            " | KL      = " + std::to_string(total_kl_loss)
        );
        log("Time=" + std::to_string(time(0) - timer_) + "s");

        timer_ = time(0);

        log("Episode metadata:\nfrequency:");
        log(freq_ / T_);
        freq_ = torch::zeros({num_actions_});

        episode_count_++;
        episode_states_.clear();
        episode_actions_.clear();
        episode_rewards_.clear();
        model_->reset_memory();
        anchor_->reset_memory();
        std::cout << "Episode passed!" << std::endl;
    }

    // ---------------------------------------------------------------
    //  logging helper
    // ---------------------------------------------------------------
    template<typename T>
    void log(const T& msg) {
        if (log_file_.is_open()) {
            log_file_ << msg << std::endl;
            log_file_.flush();
        }
    }

    int64_t param_count() {
        int64_t n = 0;
        for (const auto& p : model_->parameters())
            n += p.numel();
        for (const auto& p : value_->parameters())
            n += p.numel();
        return n;
    }

    // ---------------------------------------------------------------
    //  member variables
    // ---------------------------------------------------------------
    bool training_;
    bool warmup_finished_ = false, flip_ = false;
    int T_;
    int cnt_ = 0, cnt_warm_up_ = 0;
    static constexpr int T_initial_ = 512, T_warm_up_ = 128;
    static constexpr int num_actions_ = 7, num_channels_ = 32, grid_size_ = 31;

    int failures[3] = {}, overalls_failures = 0, total_actions = 0;
    int success[3] = {}, overalls_success = 0;

    time_t timer_;

    double gamma_ = 0.99, gamma_fap_ = 0.9;

    std::string model_dir_, dataset_dir_;

    PlayerPolicyNet model_{nullptr}, anchor_{nullptr};
    ValueNet value_{nullptr};
    std::unique_ptr<torch::optim::AdamW> optimizer_{nullptr};

    torch::Tensor prev_action_, freq_;
    std::vector<torch::Tensor> episode_states_;   // raw observations [1,C,H,W] each step
    std::vector<double> episode_rewards_;
    std::vector<int> episode_actions_;

    int episode_count_ = 0;
    std::ofstream log_file_;

    std::vector<float> sits_[2];
};
