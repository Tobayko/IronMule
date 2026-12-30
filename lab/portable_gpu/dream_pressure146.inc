// Second diagnostic. Build this only with the pinned cache145 harness.
void pressure(Cache & cache) {
    emit(0xca46);
    for (int order : {0,1}) {
        for (int id : {0,1,7,12}) {
            for (int prefix : {55,255}) {
                for (int delta : {-1,0,1,2,3}) {
                    for (int j : {0,1,2}) {
                        const int arm = order ? 2-j : j;
                        auto fill = [&] {
                            cache.reset();
                            cache.submit(sequence(id == 0 ? 1 : 0,0,prefix + delta));
                            cache.submit(sequence(id,0,prefix));
                            cache.submit(sequence(15,0,512));
                            cache.submit(sequence(15,512,511));
                        };
                        fill();
                        if (arm != 0) {
                            cache.input.clear();
                            const Rows proposed{{id,prefix,1},{15,1023,0},{15,1024,1}};
                            for (const auto & row : proposed) {
                                const int i = cache.input.add_token(row.id);
                                check(i >= 0 && cache.input.set_token_id(i, i + 1) &&
                                      cache.input.set_token_pos(i, &row.pos) &&
                                      cache.input.set_output(i, row.output));
                            }
                            check(cache.alloc.init(cache.input, cache.vocab, false));
                            const auto plan = cache.mem.init_batch(cache.alloc,512,false);
                            check(plan && plan->get_status() == LLAMA_MEMORY_STATUS_FAILED_PREPARE);
                            check(cache.kv.seq_pos_max(15) == 1022 && cache.rs.seq_pos_max(15) == 1022);
                            check(cache.kv.seq_pos_max(id) == prefix-1 && cache.rs.seq_pos_max(id) == prefix-1);
                            check(cache.kv.get_cells(15).get_used() == 1023);
                        }
                        if (arm == 2) fill();
                        const auto & active = cache.kv.get_cells(id).seq_pos_get(id);
                        check(active.size() == static_cast<size_t>(prefix));
                        for (int i = 0; i < prefix; ++i) check(active.contains({i,i}));
                        const auto result = cache.submit(sequence(id,prefix,1));
                        emit(id);
                        emit(prefix);
                        emit(delta+1);
                        emit(arm);
                        emit(result.last);
                        emit(result.pad);
                    }
                }
            }
        }
    }
    emit(0xca47);
}
